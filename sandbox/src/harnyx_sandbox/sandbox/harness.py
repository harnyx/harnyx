"""Admission and trusted supervision for compile-once, isolated query workers."""

from __future__ import annotations

import array
import asyncio
import codecs
import contextlib
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, ValidationError

from harnyx_miner_sdk._internal.tool_invoker import ToolInvoker
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.sandbox_headers import (
    EXECUTION_COMPLETED_HEADER,
    WORKSPACE_RELEASED_HEADER,
    read_session_id_header,
)
from harnyx_miner_sdk.sandbox_protocol import (
    EVALUATION_RESOURCE_POLICY_ENV,
    QUERY_CGROUP_ISOLATION_ENV,
    SANDBOX_OOM_AFFECTED,
    SANDBOX_OOM_DRAINING,
    AdmissionRequest,
    SandboxAdmission,
    SandboxResourceStatus,
)
from harnyx_miner_sdk.streaming import LlmChatFrameStream
from harnyx_miner_sdk.tools.http_models import ToolBudgetDTO
from harnyx_miner_sdk.tools.time_budget import ExecutionTimeBudgetDTO
from harnyx_sandbox.sandbox.compiler import (
    open_process_handle,
    protect_process,
    reap_process_handle,
    signal_process_handle,
)
from harnyx_sandbox.sandbox.memory import EvaluationMemoryState
from harnyx_sandbox.sandbox.query_slots import QuerySlots
from harnyx_sandbox.sandbox.tool_stream import StreamReplyDeliveryTimeoutError, SupervisorToolStream
from harnyx_sandbox.sandbox.worker_protocol import (
    MAX_FRAME_BYTES,
    MAX_PENDING_WORKER_TOOL_CALLS,
    ImageUpload,
    Invocation,
    QueryResult,
    StreamReply,
    ToolCall,
    ToolReply,
    ToolStreamClose,
    ToolStreamRead,
    WorkerError,
    WorkerMessageViolationError,
    WorkerResultProtocolError,
    WorkerTransportError,
    decode_worker_message,
    decode_worker_ready,
    read_frame,
    read_image_payload,
    send,
)
from harnyx_sandbox.sandbox.workspace import QueryWorkspaces

ToolConfig = Mapping[str, Any] | None
ToolHeaders = Mapping[str, str]
ToolFactory = Callable[[ToolConfig, ToolHeaders], Any]
logger = logging.getLogger("harnyx_sandbox.sandbox")
WORKER_KILL_GRACE_SECONDS = 1.0
WORKER_RESULT_READ_CHUNK_BYTES = 64 * 1024
MAX_WORKER_RESULT_BYTES = MAX_FRAME_BYTES
MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS = 64 * 1024
MAX_WORKER_OUTPUT_RECORDS_PER_CALLBACK = 64


class _EntrypointContext(BaseModel):
    """Validated sandbox-boundary context for every entrypoint invocation."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    time_budget: ExecutionTimeBudgetDTO
    cost_budget: ToolBudgetDTO | None = None


@dataclass
class EntrypointRequest:
    context: _EntrypointContext
    payload: dict[str, Any] = field(default_factory=dict)
    tool_config: dict[str, Any] | None = None
    admission: SandboxAdmission | None = None


@dataclass
class WorkerOutputPipe:
    read_fd: int
    write_fd: int

    @classmethod
    def open(cls) -> WorkerOutputPipe:
        read_fd, write_fd = os.pipe()
        try:
            os.set_blocking(read_fd, False)
        except BaseException:
            _close_fd(read_fd)
            _close_fd(write_fd)
            raise
        return cls(read_fd=read_fd, write_fd=write_fd)

    def close_read(self) -> None:
        _close_fd(self.read_fd)
        self.read_fd = -1

    def close_write(self) -> None:
        _close_fd(self.write_fd)
        self.write_fd = -1

    def close(self) -> None:
        self.close_read()
        self.close_write()


class WorkerOutputReader:
    """Forwards one worker output stream without occupying an executor thread."""

    def __init__(
        self,
        *,
        pipe: WorkerOutputPipe,
        payload: Mapping[str, Any],
        stream: str,
    ) -> None:
        self._pipe = pipe
        self._session_id = str(read_session_id_header(payload["headers"]))
        self._entrypoint = str(payload["entrypoint_name"])
        self._stream = stream
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._buffer = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._future: asyncio.Future[None] | None = None
        self._closed = False
        self._eof = False
        self._continuation_scheduled = False

    async def wait(self) -> None:
        if self._closed:
            return
        loop = asyncio.get_running_loop()
        self._loop = loop
        self._future = loop.create_future()
        try:
            loop.add_reader(self._pipe.read_fd, self._output_ready)
            await self._future
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._loop is not None:
            with contextlib.suppress(Exception):
                self._loop.remove_reader(self._pipe.read_fd)
        self._pipe.close_read()
        if self._future is not None and not self._future.done():
            self._future.set_result(None)

    def _output_ready(self) -> None:
        if self._closed:
            return
        remaining_records = self._emit_available(MAX_WORKER_OUTPUT_RECORDS_PER_CALLBACK)
        if remaining_records and not self._eof:
            try:
                chunk = os.read(self._pipe.read_fd, WORKER_RESULT_READ_CHUNK_BYTES)
            except BlockingIOError:
                chunk = None
            except OSError:
                chunk = b""
            if chunk == b"":
                self._eof = True
                if self._loop is not None:
                    self._loop.remove_reader(self._pipe.read_fd)
                self._buffer += self._decoder.decode(b"", final=True)
            elif chunk is not None:
                self._buffer += self._decoder.decode(chunk)
            remaining_records = self._emit_available(remaining_records)

        if self._has_available_record():
            self._schedule_continuation()
        elif self._eof and self._future is not None and not self._future.done():
            self._future.set_result(None)

    def _emit_available(self, record_budget: int) -> int:
        while record_budget and (message := self._take_next_message()) is not None:
            self._emit(message)
            record_budget -= 1
        return record_budget

    def _take_next_message(self) -> str | None:
        newline_index = self._buffer.find("\n")
        if 0 <= newline_index <= MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS:
            line = self._buffer[:newline_index]
            self._buffer = self._buffer[newline_index + 1 :]
            return line.rstrip("\r")
        if len(self._buffer) >= MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS:
            line = self._buffer[:MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS]
            self._buffer = self._buffer[MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS:]
            return line
        if self._eof and self._buffer:
            line = self._buffer
            self._buffer = ""
            return line.rstrip("\r")
        return None

    def _has_available_record(self) -> bool:
        return (
            "\n" in self._buffer
            or len(self._buffer) >= MAX_WORKER_OUTPUT_MESSAGE_CHARACTERS
            or (self._eof and bool(self._buffer))
        )

    def _schedule_continuation(self) -> None:
        if self._continuation_scheduled or self._loop is None:
            return
        self._continuation_scheduled = True
        self._loop.call_soon(self._continue_output)

    def _continue_output(self) -> None:
        self._continuation_scheduled = False
        self._output_ready()

    def _emit(self, line: str) -> None:
        record = {
            "session_id": self._session_id,
            "entrypoint": self._entrypoint,
            "stream": self._stream,
            "message": line,
        }
        prefix = "HARNYX_SANDBOX_INVOCATION_OUTPUT "
        if not self._session_id:
            record.pop("session_id")
            prefix = "HARNYX_SANDBOX_ARTIFACT_OUTPUT "
        print(
            prefix + json.dumps(record, separators=(",", ":")),
            flush=True,
        )


@dataclass
class _Child:
    spawned: asyncio.Future[int]
    exited: asyncio.Future[int]
    requested: bool = False
    pidfd: int = -1


@dataclass(slots=True)
class ExecutionCompletion:
    """Write-once terminal observation owned by the trusted supervisor."""

    completed_at: datetime | None = None
    released_workspace: str | None = None

    def seal(self) -> None:
        if self.completed_at is None:
            self.completed_at = datetime.now(UTC)

    def headers(self) -> dict[str, str]:
        headers = {} if self.completed_at is None else {EXECUTION_COMPLETED_HEADER: self.completed_at.isoformat()}
        if self.released_workspace is not None:
            headers[WORKSPACE_RELEASED_HEADER] = self.released_workspace
        return headers


async def _settle_completed_query_calls(calls: set[asyncio.Task[None]]) -> None:
    """Allow outstanding billing to settle under the cleanup bound, after timing is sealed."""
    pending = asyncio.gather(*calls, return_exceptions=True)
    done, _ = await asyncio.wait((pending,), timeout=4 * WORKER_KILL_GRACE_SECONDS)
    if not done:
        pending.cancel()


class SandboxCleanupUnconfirmedError(RuntimeError):
    """The host must retire a container whose process cleanup could not finish."""


class _WorkerChannelClosedError(RuntimeError):
    """Per-query worker socketpair disconnected after fork."""

    def __init__(self, cause_name: str, child: _Child, *, setup_complete: bool) -> None:
        super().__init__(cause_name)
        self.cause_name = cause_name
        self.child = child
        self.setup_complete = setup_complete


class _StreamReplyChannelError(RuntimeError):
    """Writing a stream reply to the worker socketpair failed."""


class _HostStreamFailureError(RuntimeError):
    """Host/supervisor-side stream failure kept distinct from query deadlines and miner errors."""

    def __init__(self, cause: BaseException) -> None:
        cause_name = type(cause).__name__
        super().__init__(str(cause) or cause_name)
        self.cause = cause
        self.cause_name = cause_name


class _Compiler:
    """Own a fresh compiler process and its forked children, never their credentials."""

    def __init__(
        self,
        artifact_path: str,
        memory: EvaluationMemoryState | None = None,
        *,
        check_accepting: Callable[[], None],
    ) -> None:
        self.memory = memory
        self.check_accepting = check_accepting
        self.generation = uuid4().hex
        self.path = artifact_path
        self.process: subprocess.Popen[bytes] | None = None
        self.control: socket.socket | None = None
        self.children: dict[str, _Child] = {}
        self.ready: asyncio.Future[WorkerError | None] = asyncio.get_running_loop().create_future()
        self.failure: Exception | None = None
        self.send_lock = asyncio.Lock()
        self.outputs: list[asyncio.Task[None]] = []
        self.task = asyncio.create_task(self._run())
        self.close_task: asyncio.Task[None] | None = None

    async def command(self, value: dict[str, object], fds: tuple[int, ...] = ()) -> None:
        control = self.control
        if control is None or self.failure is not None:
            raise RuntimeError("compiler unavailable")
        data = json.dumps(value).encode()
        ancillary = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))] if fds else []
        async with self.send_lock:
            while True:
                try:
                    if value["kind"] in {"fork", "activate"}:
                        self.check_accepting()
                    if self.memory is not None and value["kind"] in {"fork", "activate"}:
                        if self.memory.refresh().draining:
                            raise HTTPException(503, detail={"code": SANDBOX_OOM_AFFECTED})
                    control.sendmsg([data], ancillary)
                    return
                except BlockingIOError:
                    loop = asyncio.get_running_loop()
                    writable = loop.create_future()
                    loop.add_writer(control.fileno(), _wake, writable)
                    try:
                        await writable
                    finally:
                        loop.remove_writer(control.fileno())

    async def fork(self, key: str, fds: tuple[int, ...], *, workspace: str | None = None) -> _Child:
        loop = asyncio.get_running_loop()
        child = _Child(loop.create_future(), loop.create_future())
        self.children[key] = child
        await self.command({"kind": "fork", "id": key, "workspace": workspace}, fds)
        child.requested = True
        await asyncio.shield(child.spawned)
        return child

    async def stop_child(self, key: str) -> None:
        child = self.children.get(key)
        if child is None:
            return
        if not child.requested:
            self.children.pop(key, None)
            return
        cleanup_confirmed = False
        try:
            if child.pidfd < 0 or (self.failure is not None and not self._oom_draining()):
                if self._oom_draining():
                    raise SandboxCleanupUnconfirmedError("worker handle was not registered before compiler loss")
                await self.close()
                cleanup_confirmed = True
                return
            loop = asyncio.get_running_loop()
            exited = loop.create_future()
            loop.add_reader(child.pidfd, _wake, exited)
            try:
                with contextlib.suppress(ProcessLookupError):
                    signal_process_handle(child.pidfd, signal.SIGTERM)
                try:
                    await asyncio.wait_for(asyncio.shield(exited), WORKER_KILL_GRACE_SECONDS)
                except TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        signal_process_handle(child.pidfd, signal.SIGKILL)
                    await asyncio.wait_for(asyncio.shield(exited), WORKER_KILL_GRACE_SECONDS)
            finally:
                loop.remove_reader(child.pidfd)
            if self.failure is not None and self._oom_draining():
                await self._reap_adopted_child(child)
            else:
                try:
                    await asyncio.wait_for(asyncio.shield(child.exited), WORKER_KILL_GRACE_SECONDS)
                except TimeoutError:
                    if self._oom_draining():
                        await self._reap_adopted_child(child)
                    else:
                        await self.close()
            cleanup_confirmed = True
        except TimeoutError as exc:
            if self._oom_draining():
                raise SandboxCleanupUnconfirmedError("worker termination remains unconfirmed") from exc
            await self.close()
            cleanup_confirmed = True
        finally:
            # Cancellation can abandon the shielded registration waiter before
            # generation retirement completes it with an exception.
            if child.spawned.done() and not child.spawned.cancelled():
                child.spawned.exception()
            if cleanup_confirmed:
                _close_fd(child.pidfd)
                child.pidfd = -1
                self.children.pop(key, None)

    async def _reap_adopted_child(self, child: _Child) -> None:
        # Retire only the compiler so the subreaper can adopt its surviving children.
        process = self.process
        async with asyncio.timeout(WORKER_KILL_GRACE_SECONDS):
            if process is not None:
                if process.poll() is None:
                    process.kill()
                while process.poll() is None:
                    await asyncio.sleep(0.01)
            reap_process_handle(child.pidfd)
            if not child.exited.done():
                child.exited.set_result(-1)

    async def _receive(self, control: socket.socket) -> tuple[bytes, list[int]]:
        loop = asyncio.get_running_loop()
        while True:
            try:
                data, ancillary, flags, _address = control.recvmsg(65536, socket.CMSG_SPACE(array.array("i").itemsize))
            except BlockingIOError:
                readable = loop.create_future()
                loop.add_reader(control.fileno(), _wake, readable)
                try:
                    await readable
                finally:
                    loop.remove_reader(control.fileno())
                continue
            fds = []
            for level, kind, payload in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    received = array.array("i")
                    received.frombytes(payload)
                    fds.extend(received)
            if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                for fd in fds:
                    os.close(fd)
                raise RuntimeError("truncated compiler response")
            return data, fds

    async def _run(self) -> None:
        child = None
        pipes: list[WorkerOutputPipe] = []
        try:
            capability_handle = open_process_handle(os.getpid())
            try:
                signal_process_handle(capability_handle, 0)
            finally:
                os.close(capability_handle)
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            self.control = parent
            stdout = WorkerOutputPipe.open()
            pipes.append(stdout)
            stderr = WorkerOutputPipe.open()
            pipes.append(stderr)
            protect_process(subreaper=True)
            self.process = subprocess.Popen(  # noqa: S603 — fixed interpreter/module, no shell
                [sys.executable, "-I", "-m", "harnyx_sandbox.sandbox.compiler", str(child.fileno()), self.path],
                env={"PATH": os.defpath, "LANG": "C.UTF-8"},
                stdin=subprocess.DEVNULL,
                stdout=stdout.write_fd,
                stderr=stderr.write_fd,
                pass_fds=(child.fileno(),),
                start_new_session=True,
            )
            child.close()
            stdout.close_write()
            stderr.close_write()
            parent.setblocking(False)
            for pipe, stream in ((stdout, "stdout"), (stderr, "stderr")):
                self.outputs.append(
                    asyncio.create_task(
                        WorkerOutputReader(
                            pipe=pipe, payload={"headers": {}, "entrypoint_name": "compile"}, stream=stream
                        ).wait()
                    )
                )
            while True:
                data, received_fds = await self._receive(parent)
                if not data:
                    raise RuntimeError("compiler connection closed")
                try:
                    reply = json.loads(data)  # Compiler is trusted and never executes miner code.
                    if reply["kind"] == "ready":
                        logger.info(
                            "artifact compiled",
                            extra={"compile_seconds": reply["compile_seconds"], "generation": self.generation},
                        )
                        self.ready.set_result(None)
                    elif reply["kind"] == "failed":
                        if reply["code"] == "PreloadInfrastructureFailed":
                            self.failure = RuntimeError(reply["error"])
                        self.ready.set_result(
                            WorkerError(code=reply["code"], exception=reply["exception"], message=reply["error"])
                        )
                        # Keep the classified compile failure available for invocation reporting.
                        return
                    else:
                        owned = self.children.get(reply["id"])
                        if owned is not None:
                            if reply["kind"] == "spawned":
                                if len(received_fds) != 1 or owned.pidfd >= 0:
                                    raise RuntimeError("invalid worker process handle")
                                owned.pidfd = received_fds.pop()
                                try:
                                    await self.command({"kind": "activate", "id": reply["id"]})
                                except HTTPException as exc:
                                    if not owned.spawned.done():
                                        owned.spawned.set_exception(exc)
                                    continue
                            future = owned.spawned if reply["kind"] == "spawned" else owned.exited
                            if not future.done():
                                future.set_result(reply["pid"] if reply["kind"] == "spawned" else reply["status"])
                finally:
                    for fd in received_fds:
                        os.close(fd)
        except Exception as exc:
            self.failure = exc
            if not self.ready.done():
                self.ready.set_result(
                    WorkerError(code="PreloadInfrastructureFailed", exception=type(exc).__name__, message=str(exc))
                )
            for owned in self.children.values():
                if not owned.spawned.done():
                    owned.spawned.set_exception(exc)
            if not self._oom_draining() and self.close_task is None:
                self.close_task = asyncio.create_task(self._close())
        finally:
            if child is not None:
                child.close()
            for pipe in pipes:
                pipe.close_write()
                if not self.outputs:
                    pipe.close_read()

    def _oom_draining(self) -> bool:
        if self.memory is None:
            return False
        try:
            return self.memory.refresh().draining
        except (OSError, ValueError, KeyError, RuntimeError):
            return self.memory.draining

    async def close(self) -> None:
        if self.close_task is None:
            self.close_task = asyncio.create_task(self._close())
        await SandboxHarness._await_owned_cleanup(self.close_task)

    async def _close(self) -> None:
        try:
            async with asyncio.timeout(4 * WORKER_KILL_GRACE_SECONDS):
                await self._close_processes()
        except TimeoutError as exc:
            raise SandboxCleanupUnconfirmedError("sandbox process cleanup remains unconfirmed") from exc

    async def _close_processes(self) -> None:
        if not self.ready.done():
            self.ready.set_result(
                WorkerError(code="PreloadInfrastructureFailed", exception="RuntimeError", message="compiler stopped")
            )
        self.task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.task
        if self.control is not None:
            self.control.close()
        process = self.process
        if process is not None:
            # Workers cannot change process groups; subreaper adopts them if compiler dies.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            deadline = time.monotonic() + WORKER_KILL_GRACE_SECONDS
            while process.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            while process.poll() is None:
                await asyncio.sleep(0.01)
            while True:
                try:
                    pid, _status = os.waitpid(-process.pid, os.WNOHANG)
                except ChildProcessError:
                    break
                if pid == 0:
                    await asyncio.sleep(0.01)
        for owned in self.children.values():
            if not owned.spawned.done():
                owned.spawned.set_exception(RuntimeError("compiler generation retired before worker activation"))
            if not owned.exited.done():
                owned.exited.set_result(-1)
            _close_fd(owned.pidfd)
            owned.pidfd = -1
        self.children.clear()
        for task in self.outputs:
            with contextlib.suppress(Exception):
                await task


def _wake(future: asyncio.Future[None]) -> None:
    if not future.done():
        future.set_result(None)


@dataclass
class _Reservation:
    admission: SandboxAdmission
    expiry: asyncio.TimerHandle
    activated: bool = False
    cleanup_confirmed: bool = True


class SandboxHarness:
    """Authorize each query by its private connection, outside miner memory."""

    def __init__(self, *, artifact_path: str | None = None, tool_factory: ToolFactory | None = None) -> None:
        self.artifact_path = artifact_path
        self._tool_factory = tool_factory
        self._compiler: _Compiler | None = None
        self._reservations: dict[str, _Reservation] = {}
        self._closing = False
        self._retired = asyncio.Event()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._invocations: set[asyncio.Task[Any]] = set()
        self._startup_waiters = 0
        self._memory: EvaluationMemoryState | None = None
        self._slots: asyncio.Semaphore | None = None
        self._workspaces: QueryWorkspaces | None = None
        self._query_slots: QuerySlots | None = None

    def initialize_resources(self) -> None:
        if os.getenv(EVALUATION_RESOURCE_POLICY_ENV) != "1" or self._memory is not None:
            return
        if os.getenv(QUERY_CGROUP_ISOLATION_ENV) == "1":
            if not os.path.ismount("/gate"):
                raise RuntimeError("query cgroup isolation requested without /gate mount")
            query_slots = QuerySlots.connect()
            try:
                memory = EvaluationMemoryState(query_slots=query_slots)
                workspaces = QueryWorkspaces() if os.path.ismount("/sandbox/queries") else None
            except BaseException:
                query_slots.close()
                raise
            self._memory = memory
            self._query_slots = query_slots
            self._slots = asyncio.Semaphore(query_slots.slot_count)
            self._workspaces = workspaces
            return
        self._memory = EvaluationMemoryState()
        self._slots = asyncio.Semaphore(10)
        # Only launchers supplying a workspace mount enable file I/O.
        if os.path.ismount("/sandbox/queries"):
            self._workspaces = QueryWorkspaces()

    def resource_status(self) -> SandboxResourceStatus:
        if self._memory is None:
            return SandboxResourceStatus(counter_status="disabled", oom_kill_count=0, draining=False)
        try:
            return self._memory.refresh()
        except (OSError, ValueError, KeyError, RuntimeError):
            return SandboxResourceStatus(
                counter_status="unavailable",
                oom_kill_count=self._memory.oom_kill_count,
                draining=self._memory.draining,
                leaf_oom_count=self._memory.leaf_oom_count,
            )

    def _check_resources(self, *, started: bool = False) -> None:
        status = self.resource_status()
        if status.draining:
            raise HTTPException(503, detail={"code": SANDBOX_OOM_AFFECTED if started else SANDBOX_OOM_DRAINING})
        if status.counter_status == "unavailable":
            raise HTTPException(503, detail={"code": "SandboxResourceUnavailable"})

    def _check_accepting(self) -> None:
        if self._retired.is_set():
            raise SandboxCleanupUnconfirmedError("sandbox cleanup remains unconfirmed")
        if self._closing:
            raise HTTPException(503, detail={"error": "sandbox closing"})

    async def reserve(self, request: AdmissionRequest, headers: ToolHeaders) -> SandboxAdmission:
        self._check_accepting()
        self._check_resources()
        acquired = False
        began = time.monotonic_ns()
        try:
            if self._slots is not None:
                async with asyncio.timeout(request.limit_seconds):
                    while True:
                        self._check_accepting()
                        self._check_resources()
                        try:
                            async with asyncio.timeout(0.1):
                                await self._slots.acquire()
                            acquired = True
                            break
                        except TimeoutError:
                            pass
            self._check_resources()
            return await self._reserve(request, headers, began=began)
        except TimeoutError as exc:
            if acquired and self._slots is not None:
                self._slots.release()
            raise HTTPException(
                504, detail={"error": "admission deadline exceeded", "exception": "TimeoutError"}
            ) from exc
        except BaseException:
            if acquired and self._slots is not None:
                self._slots.release()
            raise

    async def _reserve(self, request: AdmissionRequest, headers: ToolHeaders, *, began: int) -> SandboxAdmission:
        del headers  # Admission does not carry credentials into the compiler.
        self._check_accepting()
        self._check_resources()
        compiler = self._compiler
        if compiler is not None and (compiler.failure is not None or compiler.close_task is not None):
            await compiler.close()
            if self._compiler is compiler:
                self._compiler = None
            compiler = self._compiler
        self._check_accepting()
        self._check_resources()
        if compiler is None:
            path = self.artifact_path if self.artifact_path is not None else os.getenv("AGENT_PATH", "")
            compiler = self._compiler = _Compiler(path, self._memory, check_accepting=self._check_accepting)
        self._startup_waiters += 1
        try:
            async with asyncio.timeout(request.limit_seconds):
                retirement = asyncio.create_task(self._retired.wait())
                try:
                    await asyncio.wait((compiler.ready, retirement), return_when=asyncio.FIRST_COMPLETED)
                    self._check_accepting()
                    failure = compiler.ready.result()
                finally:
                    retirement.cancel()
                    await asyncio.gather(retirement, return_exceptions=True)
            if failure is not None and failure.code == "PreloadInfrastructureFailed":
                self._check_resources()
                self._unwrap_result(QueryResult(error=failure))
        except TimeoutError as exc:
            raise HTTPException(
                504, detail={"error": "admission deadline exceeded", "exception": "TimeoutError"}
            ) from exc
        finally:
            self._startup_waiters -= 1
            if not compiler.ready.done() and self._startup_waiters == 0:
                await compiler.close()
                if self._compiler is compiler:
                    self._compiler = None
        start = began if request.include_wait_in_budget else time.monotonic_ns()
        self._check_accepting()
        self._check_resources()
        admission = SandboxAdmission(
            workspace_id=request.workspace_id,
            reservation_id=uuid4().hex,
            generation=compiler.generation,
            deadline_monotonic_ns=start + int(request.limit_seconds * 1_000_000_000),
        )
        expiry = asyncio.get_running_loop().call_later(
            max(0, (admission.deadline_monotonic_ns - time.monotonic_ns()) / 1e9), self.release, admission
        )
        self._reservations[admission.reservation_id] = _Reservation(admission, expiry)
        return admission

    def release(self, admission: SandboxAdmission) -> None:
        item = self._reservations.get(admission.reservation_id)
        if item is not None and item.admission == admission and not item.activated:
            self._release_slot(admission)

    def _release_slot(self, admission: SandboxAdmission) -> None:
        item = self._reservations.pop(admission.reservation_id, None)
        if item is not None:
            item.expiry.cancel()
            if self._slots is not None:
                self._slots.release()

    async def close(self) -> None:
        self._closing = True
        for item in tuple(self._reservations.values()):
            self.release(item.admission)
        for task in tuple(self._invocations):
            task.cancel()
        if self._compiler is not None:
            await self._compiler.close()
        await asyncio.gather(*self._invocations, return_exceptions=True)
        if self._workspaces is not None:
            self._workspaces.close()
        if self._query_slots is not None:
            self._query_slots.close()

    async def invoke(
        self, entrypoint_name: str, body: EntrypointRequest, *,
        headers: ToolHeaders | None = None, completion: ExecutionCompletion | None = None,
    ) -> Any:
        completion = completion or ExecutionCompletion()
        context_data = body.context.model_dump(mode="json", exclude_none=True)
        if entrypoint_name == "query":
            try:
                ContextSnapshot.model_validate(context_data)
            except ValidationError as exc:
                raise HTTPException(422, detail=exc.errors(include_input=False)) from exc
        admission = body.admission or await self.reserve(
            AdmissionRequest(limit_seconds=body.context.time_budget.limit_seconds), {}
        )
        compiler = self._compiler
        item = self._reservations.get(admission.reservation_id)
        if (
            compiler is None
            or compiler.generation != admission.generation
            or item is None
            or item.admission != admission
        ):
            raise HTTPException(409, detail={"error": "expired admission"})
        if item.activated:
            raise HTTPException(409, detail={"error": "admission already consumed"})
        self._check_resources(started=True)
        self._check_accepting()
        item.activated = True
        item.expiry.cancel()
        task = asyncio.current_task()
        if task is not None:
            self._invocations.add(task)
        cleanup_confirmed = True
        try:
            failure = compiler.ready.result()
            if failure is not None:
                completion.seal()
                return self._unwrap_result(QueryResult(error=failure))
            remaining = (admission.deadline_monotonic_ns - time.monotonic_ns()) / 1e9
            slot_fd = self._query_slots.claim(admission.reservation_id) if self._query_slots is not None else None
            if slot_fd is not None:
                self._check_resources(started=True)
            async with asyncio.timeout(max(0, remaining)) as execution_deadline:
                return await self._invoke_child(
                    compiler,
                    slot_fd,
                    admission,
                    Invocation(entrypoint=entrypoint_name, payload=body.payload, context=context_data),
                    body.tool_config,
                    headers or {},
                    execution_deadline=execution_deadline,
                    completion=completion,
                )
        except TimeoutError as exc:
            self._check_resources(started=True)
            raise HTTPException(
                504, detail={"error": "entrypoint deadline exceeded", "exception": "TimeoutError"}
            ) from exc
        except SandboxCleanupUnconfirmedError:
            cleanup_confirmed = False
            raise
        except HTTPException:
            self._check_resources(started=True)
            raise
        except Exception as exc:
            self._check_resources(started=True)
            if self._query_slots is not None and self._query_slots.isolated_oom_confirmed(admission.reservation_id):
                raise HTTPException(
                    500,
                    detail={
                        "code": "UnhandledException",
                        "error": "query memory limit exceeded",
                        "exception": "MemoryError",
                    },
                ) from exc
            if isinstance(exc, _HostStreamFailureError):
                logger.warning(
                    "entrypoint failed due to supervisor stream error",
                    extra={
                        "entrypoint": entrypoint_name,
                        "session_id": read_session_id_header(headers or {}),
                        "exception": exc.cause_name,
                    },
                )
                raise HTTPException(
                    500, detail={"error": "entrypoint worker failed", "exception": exc.cause_name}
                ) from exc.cause
            if isinstance(exc, _WorkerChannelClosedError):
                exit_status = (
                    exc.child.exited.result()
                    if exc.child.exited.done() and not exc.child.exited.cancelled()
                    else None
                )
                if self._is_isolated_worker_failure(compiler, exc):
                    logger.warning(
                        "entrypoint worker terminated unexpectedly on healthy sandbox",
                        extra={
                            "entrypoint": entrypoint_name,
                            "session_id": read_session_id_header(headers or {}),
                            "exception": exc.cause_name,
                            "exit_status": exit_status,
                        },
                    )
                    raise HTTPException(
                        500,
                        detail={
                            "code": "UnhandledException",
                            "error": f"entrypoint worker terminated unexpectedly: {exc.cause_name}",
                            "exception": exc.cause_name,
                        },
                    ) from exc
                logger.warning(
                    "entrypoint worker failed before miner isolation boundary",
                    extra={
                        "entrypoint": entrypoint_name,
                        "session_id": read_session_id_header(headers or {}),
                        "exception": exc.cause_name,
                        "setup_complete": exc.setup_complete,
                        "exit_status": exit_status,
                    },
                )
                raise HTTPException(
                    500, detail={"error": "entrypoint worker failed", "exception": exc.cause_name}
                ) from exc
            raise HTTPException(
                500, detail={"error": "entrypoint worker failed", "exception": type(exc).__name__}
            ) from exc
        finally:
            if cleanup_confirmed and item.cleanup_confirmed:
                if self._query_slots is not None and self._query_slots.has_owner(admission.reservation_id):
                    try:
                        if self._memory is not None:
                            self._memory.finalize_slot(admission.reservation_id)
                        else:
                            slot = self._query_slots.slot_for(admission.reservation_id)
                            if slot is not None:
                                self._query_slots.release(admission.reservation_id, finalized_events=slot.last_observed)
                    except Exception:
                        logger.exception(
                            "failed to finalize query cgroup leaf; retiring sandbox",
                            extra={"reservation_id": admission.reservation_id},
                        )
                        item.cleanup_confirmed = False
                        self._retired.set()
                if item.cleanup_confirmed:
                    self._release_slot(admission)
                    completion.released_workspace = admission.workspace_id
            if task is not None:
                self._invocations.discard(task)

    async def _invoke_child(
        self,
        compiler: _Compiler,
        slot_fd: int | None,
        admission: SandboxAdmission,
        request: Invocation,
        config: ToolConfig,
        headers: ToolHeaders,
        *,
        execution_deadline: asyncio.Timeout | None = None,
        completion: ExecutionCompletion | None = None,
    ) -> Any:
        completion = completion or ExecutionCompletion()
        with contextlib.ExitStack() as resources:
            parent, child = socket.socketpair()
            resources.callback(parent.close)
            resources.callback(child.close)
            stdout = WorkerOutputPipe.open()
            resources.callback(stdout.close)
            stderr = WorkerOutputPipe.open()
            resources.callback(stderr.close)
            writer = None
            outputs: list[asyncio.Task[None]] = []
            calls: set[asyncio.Task[None]] = set()
            stream_tasks: set[asyncio.Task[None]] = set()
            streams: dict[int, SupervisorToolStream] = {}
            proxy = None
            active = True
            result_received = False
            workspace: str | None = None
            host_stream_failure: BaseException | None = None
            query_result: QueryResult | None = None
            channel_disconnect: _WorkerChannelClosedError | None = None
            protocol_violation: WorkerMessageViolationError | None = None
            try:
                workspace = self._prepare_workspace(admission)
                for pipe, stream in ((stdout, "stdout"), (stderr, "stderr")):
                    reader = WorkerOutputReader(
                        pipe=pipe, payload={"headers": headers, "entrypoint_name": request.entrypoint}, stream=stream
                    )
                    resources.callback(reader.close)
                    outputs.append(asyncio.create_task(reader.wait()))
                proxy = self._tool_factory(config, headers) if self._tool_factory else None
                worker_child = await compiler.fork(
                    admission.reservation_id,
                    (child.fileno(), stdout.write_fd, stderr.write_fd)
                    + ((slot_fd,) if slot_fd is not None else ()),
                    workspace=workspace,
                )
                child.close()
                stdout.close_write()
                stderr.close_write()
                parent.setblocking(False)
                reader, writer = await asyncio.open_connection(sock=parent)
                setup_complete = False
                try:
                    await _await_worker_ready(reader)
                    setup_complete = True
                    await send(writer, request)
                    last_call_id = -1
                    image_call: asyncio.Task[None] | None = None
                    write_lock = asyncio.Lock()

                    async def execute(call: ToolCall | ImageUpload, image_data: bytes | None = None) -> None:
                        try:
                            result = await _invoke_worker_tool(proxy, call, image_data)
                            reply = ToolReply(call_id=call.call_id, result=result)
                        except Exception as exc:
                            reply = ToolReply(call_id=call.call_id, error=str(exc))
                        async with write_lock:
                            if active and not writer.is_closing():
                                with contextlib.suppress(ConnectionError, WorkerResultProtocolError):
                                    await send(writer, reply)

                    async def reply_stream(reply: StreamReply) -> None:
                        async with write_lock:
                            if not active:
                                return
                            if writer.is_closing():
                                raise _StreamReplyChannelError("worker connection is closing")
                            try:
                                await send(writer, reply)
                            except ConnectionError as exc:
                                raise _StreamReplyChannelError(type(exc).__name__) from exc

                    while True:
                        try:
                            frame = await read_frame(reader)
                            try:
                                message = await asyncio.to_thread(decode_worker_message, frame)
                            except (ValueError, WorkerMessageViolationError) as exc:
                                raise WorkerMessageViolationError("invalid worker message") from exc
                            if isinstance(message, QueryResult):
                                _validate_worker_result(message)
                                completion.seal()
                                result_received = True
                                if execution_deadline is not None:
                                    execution_deadline.reschedule(None)
                                active = False
                                _cancel_streams(streams)
                                await _settle_completed_query_calls(calls)
                                query_result = message
                                break
                            if isinstance(message, ToolStreamRead | ToolStreamClose):
                                _apply_stream_control(streams, message)
                                continue
                            if message.call_id <= last_call_id:
                                raise WorkerMessageViolationError("worker tool call IDs must increase")
                            last_call_id = message.call_id
                            image_data = await _read_call_image(reader, message, image_call)
                        except WorkerMessageViolationError as exc:
                            completion.seal()
                            if execution_deadline is not None:
                                execution_deadline.reschedule(None)
                            active = False
                            _cancel_streams(streams)
                            protocol_violation = exc
                            break
                        # Controls are serviced at capacity; excess ordinary calls retain FIFO waiting.
                        if len(calls) >= MAX_PENDING_WORKER_TOOL_CALLS:
                            await asyncio.wait(calls, return_when=asyncio.FIRST_COMPLETED)
                        if (isinstance(message, ToolCall) and message.method == "llm_chat"
                                and message.kwargs.get("stream") is True):
                            async def open_stream(call: ToolCall = message) -> LlmChatFrameStream:
                                if proxy is None:
                                    raise RuntimeError("no tool invoker bound in this context")
                                return await proxy.invoke_llm_chat_stream(kwargs=call.kwargs)

                            stream = SupervisorToolStream(message, open_stream, reply_stream)
                            streams[message.call_id] = stream
                            call_task = asyncio.create_task(stream.run())
                            stream.task = call_task
                            stream_tasks.add(call_task)

                            def stream_done(task: asyncio.Task[None], call_id: int = message.call_id) -> None:
                                nonlocal host_stream_failure
                                streams.pop(call_id, None)
                                stream_exc = _host_stream_exception(task)
                                if stream_exc is not None:
                                    host_stream_failure = host_stream_failure or stream_exc
                                if not task.cancelled() and task.exception() is not None:
                                    # The shared connection could not carry a terminal reply.
                                    # Closing it wakes the worker rather than leaving a pending read.
                                    writer.close()

                            call_task.add_done_callback(stream_done)
                        else:
                            call_task = asyncio.create_task(execute(message, image_data))
                        if isinstance(message, ImageUpload):
                            image_call = call_task
                        calls.add(call_task)
                        call_task.add_done_callback(calls.discard)
                except (BrokenPipeError, ConnectionResetError, WorkerTransportError) as exc:
                    channel_disconnect = _WorkerChannelClosedError(
                        type(exc).__name__,
                        worker_child,
                        setup_complete=setup_complete,
                    )
            finally:
                completion.seal()
                active = False
                if writer is not None:
                    writer.close()
                else:
                    parent.close()
                child.close()
                stdout.close_write()
                stderr.close_write()

                for call_task in calls:
                    call_task.cancel()

                async def cleanup() -> None:
                    try:
                        try:
                            await self._stop_query_child(compiler, admission.reservation_id, workspace)
                            await asyncio.gather(*outputs, *calls, return_exceptions=True)
                        finally:
                            if proxy is not None:
                                await proxy.aclose()
                    except Exception as exc:
                        # Record ownership before the waiter can propagate caller cancellation.
                        reservation = self._reservations.get(admission.reservation_id)
                        if reservation is not None:
                            reservation.cleanup_confirmed = False
                        if isinstance(exc, SandboxCleanupUnconfirmedError):
                            raise
                        raise SandboxCleanupUnconfirmedError("worker cleanup remains unconfirmed") from exc

                try:
                    cleanup_task = asyncio.create_task(cleanup())
                    self._cleanup_tasks.add(cleanup_task)

                    def cleanup_done(task: asyncio.Task[None]) -> None:
                        self._cleanup_tasks.discard(task)
                        if not task.cancelled():
                            task.exception()

                    cleanup_task.add_done_callback(cleanup_done)
                    # asyncio.wait does not wait for cancellation-resistant cleanup.
                    waiter = asyncio.create_task(self._wait_cleanup(cleanup_task, admission))
                    await self._await_owned_cleanup(waiter)
                except SandboxCleanupUnconfirmedError:
                    if not result_received or not compiler._oom_draining():
                        raise
                    logger.exception("preserving received OOM-drain result while retaining worker cleanup ownership")

            return self._resolve_child_outcome(
                host_stream_failure=host_stream_failure or _first_host_stream_failure(stream_tasks),
                query_result=query_result,
                protocol_violation=protocol_violation,
                channel_disconnect=channel_disconnect,
            )

    def _resolve_child_outcome(
        self,
        *,
        host_stream_failure: BaseException | None,
        query_result: QueryResult | None,
        protocol_violation: WorkerMessageViolationError | None,
        channel_disconnect: _WorkerChannelClosedError | None,
    ) -> Any:
        if host_stream_failure is not None:
            raise _HostStreamFailureError(host_stream_failure) from host_stream_failure
        if query_result is not None:
            return self._unwrap_result(query_result)
        if protocol_violation is not None:
            return self._unwrap_result(
                QueryResult(
                    error=WorkerError(
                        code="UnhandledException",
                        exception="WorkerMessageViolationError",
                        message=str(protocol_violation),
                    )
                )
            )
        if channel_disconnect is not None:
            raise channel_disconnect
        raise RuntimeError("entrypoint worker loop exited without outcome")

    def _is_isolated_worker_failure(self, compiler: _Compiler, exc: _WorkerChannelClosedError) -> bool:
        if not exc.setup_complete or self._closing or self._retired.is_set():
            return False
        if compiler.failure is not None or compiler.close_task is not None:
            return False
        if compiler.process is not None and compiler.process.poll() is not None:
            return False
        if not exc.child.exited.done() or exc.child.exited.cancelled():
            return False
        return exc.child.exited.result() >= 0

    def _prepare_workspace(self, admission: SandboxAdmission) -> str | None:
        if os.path.ismount("/sandbox/problem-inputs"):
            if self._workspaces is None or admission.workspace_id is None:
                raise RuntimeError("missing prepared competition workspace")
            return self._workspaces.prepared(admission.workspace_id)
        return self._workspaces.prepare() if self._workspaces is not None else None

    async def _stop_query_child(self, compiler: _Compiler, key: str, workspace: str | None) -> None:
        await compiler.stop_child(key)
        if self._query_slots is not None and self._query_slots.has_owner(key):
            if not await asyncio.to_thread(self._query_slots.wait_empty, key):
                raise SandboxCleanupUnconfirmedError("query cgroup leaf remains populated")
        if workspace is not None and self._workspaces is not None:
            self._workspaces.remove_later(workspace)

    async def _wait_cleanup(self, task: asyncio.Task[None], admission: SandboxAdmission) -> None:
        done, _ = await asyncio.wait((task,), timeout=4 * WORKER_KILL_GRACE_SECONDS)
        if not done:
            reservation = self._reservations.get(admission.reservation_id)
            if reservation is not None:
                reservation.cleanup_confirmed = False
            self._retired.set()
            # Keep the task owned until the host removes this container.
            task.cancel()
            raise SandboxCleanupUnconfirmedError("query cleanup deadline exceeded")
        try:
            task.result()
        except SandboxCleanupUnconfirmedError:
            self._retired.set()
            raise

    @staticmethod
    def _unwrap_result(result: QueryResult) -> Any:
        if result.error is None:
            return result.result
        error = result.error
        raise HTTPException(
            404 if error.code == "MissingEntrypoint" else 500,
            detail={"code": error.code, "exception": error.exception, "error": error.message},
        )

    def create_router(self) -> APIRouter:
        """Return a FastAPI router exposing entrypoint invocation endpoints."""
        router = APIRouter()

        @router.post(
            "/{entrypoint_name}",
            tags=["entrypoints"],
            description="Invoke a registered entrypoint by name in a sandboxed worker process.",
        )
        async def dispatch(
            entrypoint_name: str,
            body: EntrypointRequest,
            request: Request,
            response: Response,
        ) -> dict[str, Any]:
            headers = request.headers
            completion = ExecutionCompletion()
            request.state.execution_completion = completion
            try:
                result = await self.invoke(entrypoint_name, body, headers=headers, completion=completion)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc), headers=completion.headers()) from exc
            except HTTPException as exc:
                exc.headers = {**(exc.headers or {}), **completion.headers()}
                raise
            except SandboxCleanupUnconfirmedError:
                raise
            except Exception as exc:
                session_id = read_session_id_header(headers)
                logger.exception(
                    "sandbox entrypoint failed",
                    extra={
                        "entrypoint": entrypoint_name,
                        "session_id": session_id,
                    },
                )
                raise HTTPException(
                    status_code=500,
                    headers=completion.headers(),
                    detail={
                        "error": str(exc),
                        "exception": exc.__class__.__name__,
                    },
                ) from exc
            response.headers.update(completion.headers())
            return {"ok": True, "result": result}

        return router

    @staticmethod
    async def _await_owned_cleanup(task: asyncio.Task[None]) -> None:
        cancellation: asyncio.CancelledError | None = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                if task.cancelled():
                    break
                cancellation = exc
            except BaseException:
                break
        try:
            task.result()
        except BaseException as exc:
            if cancellation is not None:
                raise cancellation from exc
            raise
        if cancellation is not None:
            raise cancellation


def _host_stream_exception(task: asyncio.Task[None]) -> BaseException | None:
    if not task.done() or task.cancelled():
        return None
    exc = task.exception()
    if exc is None or isinstance(exc, (_StreamReplyChannelError, StreamReplyDeliveryTimeoutError)):
        return None
    return exc


def _first_host_stream_failure(stream_tasks: set[asyncio.Task[None]]) -> BaseException | None:
    for task in stream_tasks:
        exc = _host_stream_exception(task)
        if exc is not None:
            return exc
    return None


async def _await_worker_ready(reader: asyncio.StreamReader) -> None:
    frame = await read_frame(reader)
    try:
        decode_worker_ready(frame)
    except (ValueError, WorkerMessageViolationError) as exc:
        raise RuntimeError("invalid frame before worker setup completion") from exc


def _cancel_streams(streams: dict[int, SupervisorToolStream]) -> None:
    for stream in streams.values():
        if stream.task is not None and not stream.task.done() and not stream.task.cancelling():
            stream.task.cancel()


def _apply_stream_control(
    streams: dict[int, SupervisorToolStream],
    message: ToolStreamRead | ToolStreamClose,
) -> None:
    stream = streams.get(message.call_id)
    if stream is None:
        raise WorkerMessageViolationError("control for unknown stream")
    if isinstance(message, ToolStreamRead):
        stream.read()
    else:
        stream.close()


def _validate_worker_result(message: QueryResult) -> None:
    if message.error is not None and message.error.code not in {
        "PreloadFailed",
        "MissingEntrypoint",
        "UnhandledException",
    }:
        raise WorkerMessageViolationError("worker cannot report infrastructure failures")


def _close_fd(fd: int) -> None:
    with contextlib.suppress(OSError):
        os.close(fd)


async def _read_call_image(
    reader: asyncio.StreamReader, message: ToolCall | ImageUpload, active: asyncio.Task[None] | None,
) -> bytes | None:
    if not isinstance(message, ImageUpload):
        return None
    if active is not None and not active.done():
        raise WorkerMessageViolationError("only one image upload may be in flight")
    return await read_image_payload(reader, message.request.size_bytes)


async def _invoke_worker_tool(proxy: ToolInvoker | None, call: ToolCall | ImageUpload, data: bytes | None) -> Any:
    if proxy is None:
        raise RuntimeError("no tool invoker bound in this context")
    if isinstance(call, ImageUpload):
        if data is None:
            raise RuntimeError("missing image payload")
        return (await proxy.upload_image(data, call.request)).model_dump(mode="json")
    return await proxy.invoke(call.method, args=call.args, kwargs=call.kwargs)
