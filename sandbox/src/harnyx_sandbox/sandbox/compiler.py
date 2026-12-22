"""Clean compiler and fork parent. Never execute miner code in this process."""

from __future__ import annotations

import array
import asyncio
import contextlib
import ctypes
import errno
import fcntl
import importlib.abc
import importlib.machinery
import io
import json
import os
import select
import signal
import socket
import struct
import sys
import tempfile
import termios
import time
import types
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from harnyx_miner_sdk._internal.tool_invoker import bind_tool_invoker
from harnyx_miner_sdk.context import ContextSnapshot
from harnyx_miner_sdk.decorators import get_entrypoint
from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV
from harnyx_miner_sdk.tools.image_models import ImageReference, ImageUploadRequest
from harnyx_miner_sdk.tools.proxy import ToolInvocationError
from harnyx_sandbox.sandbox.tool_stream import WorkerToolStream
from harnyx_sandbox.sandbox.worker_protocol import (
    HOST_REPLY,
    MAX_PENDING_WORKER_TOOL_CALLS,
    ImageUpload,
    Invocation,
    QueryResult,
    StreamReply,
    ToolCall,
    ToolStreamClose,
    ToolStreamRead,
    WorkerError,
    WorkerReady,
    encode,
    load_json,
    read_frame,
    send,
)

# Linux workers preload the filter library before forking or loading miner code.
if sys.platform == "linux":
    import pyseccomp as seccomp


def open_process_handle(pid: int) -> int:
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.pidfd_open(pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "cannot open worker process handle")
    os.set_inheritable(fd, False)
    return fd


def signal_process_handle(fd: int, number: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.pidfd_send_signal(fd, number, None, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot signal worker process handle")


def reap_process_handle(fd: int) -> None:
    """Reap an already-exited adopted child using its pinned process handle."""
    libc = ctypes.CDLL(None, use_errno=True)
    info = ctypes.create_string_buffer(128)  # Linux siginfo_t; result status is not used for attribution.
    # Linux P_PIDFD is 3. Some supported CPython builds omit os.P_PIDFD despite kernel support.
    if libc.waitid(3, fd, ctypes.byref(info), os.WEXITED) != 0:
        number = ctypes.get_errno()
        if number != errno.ECHILD:  # The compiler may already have reaped the exited child.
            raise OSError(number, "cannot reap adopted worker process handle")


def protect_process(*, subreaper: bool = False) -> None:
    """Prevent same-UID processes reading this process's memory and descriptors."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        raise OSError(ctypes.get_errno(), "cannot disable process dumping")
    if subreaper and libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot enable orphan reaping")


def restrict_worker() -> None:
    if sys.platform != "linux":
        raise RuntimeError("Sandbox worker isolation requires Linux")
    protect_process()
    # Every operation is denied unless this runtime explicitly needs it.
    rules = seccomp.SyscallFilter(defaction=seccomp.ERRNO(errno.EPERM))
    for name in (
        "read",
        "write",
        "readv",
        "writev",
        "pread64",
        "pwrite64",
        "close",
        "close_range",
        "fstat",
        "newfstatat",
        "stat",
        "lstat",
        "statx",
        "lseek",
        "getdents64",
        "open",
        "openat",
        "access",
        "faccessat",
        "faccessat2",
        "readlink",
        "readlinkat",
        "getcwd",
        "chdir",
        "fchdir",
        "dup",
        "dup2",
        "dup3",
        "mmap",
        "mprotect",
        "munmap",
        "mremap",
        "madvise",
        "brk",
        "msync",
        "futex",
        "set_robust_list",
        "rseq",
        "arch_prctl",
        "rt_sigaction",
        "rt_sigprocmask",
        "rt_sigreturn",
        "sigaltstack",
        "getpid",
        "getppid",
        "gettid",
        "getuid",
        "geteuid",
        "getgid",
        "getegid",
        "getgroups",
        "clock_gettime",
        "clock_getres",
        "clock_nanosleep",
        "nanosleep",
        "gettimeofday",
        "time",
        "getrandom",
        "uname",
        "sysinfo",
        "getrusage",
        "times",
        "getrlimit",
        "setrlimit",
        "sched_yield",
        "sched_getaffinity",
        "sched_getscheduler",
        "sched_getparam",
        "poll",
        "ppoll",
        "select",
        "pselect6",
        "epoll_create",
        "epoll_create1",
        "epoll_ctl",
        "epoll_wait",
        "epoll_pwait",
        "eventfd",
        "eventfd2",
        "pipe",
        "pipe2",
        "getsockname",
        "getpeername",
        "getsockopt",
        "setsockopt",
        "sendto",
        "recvfrom",
        "shutdown",
        "mkdir",
        "mkdirat",
        "unlink",
        "unlinkat",
        "rmdir",
        "rename",
        "renameat",
        "renameat2",
        "ftruncate",
        "truncate",
        "fsync",
        "fdatasync",
        "flock",
        "fchmod",
        "chmod",
        "umask",
        "utimensat",
        "statfs",
        "fstatfs",
        "exit",
        "exit_group",
        "restart_syscall",
    ):
        rules.add_rule(seccomp.ALLOW, name)
    # The worker uses an inherited, already-connected private channel. A Unix
    # socket pair is still needed when asyncio initializes its self-pipe, but
    # miner code must not create Internet sockets or establish connections.
    rules.add_rule(seccomp.ALLOW, "socketpair", seccomp.Arg(0, seccomp.EQ, socket.AF_UNIX))
    # Descriptor ownership and async notification commands can signal peers
    # without calling kill. Permit only ordinary descriptor operations.
    for command in (
        fcntl.F_DUPFD,
        fcntl.F_DUPFD_CLOEXEC,
        fcntl.F_GETFD,
        fcntl.F_SETFD,
        fcntl.F_GETFL,
        fcntl.F_GETLK,
        fcntl.F_SETLK,
        fcntl.F_SETLKW,
    ):
        rules.add_rule(seccomp.ALLOW, "fcntl", seccomp.Arg(1, seccomp.EQ, command))
    rules.add_rule(
        seccomp.ALLOW,
        "fcntl",
        seccomp.Arg(1, seccomp.EQ, fcntl.F_SETFL),
        seccomp.Arg(2, seccomp.MASKED_EQ, os.O_ASYNC, 0),
    )
    for command in (termios.TCGETS, termios.TIOCGWINSZ, termios.FIONREAD, termios.FIONBIO, termios.FIOCLEX):
        rules.add_rule(seccomp.ALLOW, "ioctl", seccomp.Arg(1, seccomp.EQ, command))
    pid = os.getpid()
    for name in ("kill", "tkill", "rt_sigqueueinfo"):
        rules.add_rule(seccomp.ALLOW, name, seccomp.Arg(0, seccomp.EQ, pid))
    for name in ("tgkill", "rt_tgsigqueueinfo"):
        rules.add_rule(seccomp.ALLOW, name, seccomp.Arg(0, seccomp.EQ, pid), seccomp.Arg(1, seccomp.EQ, pid))
    for name in ("prlimit64", "sched_setaffinity", "sched_setscheduler", "sched_setparam", "sched_setattr"):
        for target in (0, pid):
            rules.add_rule(seccomp.ALLOW, name, seccomp.Arg(0, seccomp.EQ, target))
    for target in (0, pid):
        rules.add_rule(seccomp.ALLOW, "setpriority", seccomp.Arg(0, seccomp.EQ, 0), seccomp.Arg(1, seccomp.EQ, target))
    rules.load()


class ConnectionInvoker:
    """SDK invoker with authority supplied solely by its host-side connection."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader = reader
        self.writer = writer
        self.calls: dict[int, asyncio.Future[Any]] = {}
        self.streams: dict[int, WorkerToolStream] = {}
        self.next_call = 0
        self.write_lock = asyncio.Lock()
        self.slots = asyncio.Semaphore(MAX_PENDING_WORKER_TOOL_CALLS)
        self.upload_slot = asyncio.Semaphore(1)
        self.uploads: set[asyncio.Task[ImageReference]] = set()

    async def invoke(
        self, method: str, *, args: Sequence[Any] | None = None, kwargs: Mapping[str, Any] | None = None
    ) -> Any:
        await self.slots.acquire()
        call_id = self.next_call
        self.next_call += 1
        future = asyncio.get_running_loop().create_future()
        self.calls[call_id] = future

        def release(completed: asyncio.Future[Any]) -> None:
            self.calls.pop(call_id, None)
            self.slots.release()
            if not completed.cancelled():
                completed.exception()  # The miner may have stopped awaiting this call.

        future.add_done_callback(release)
        sent = False
        try:
            frame = encode(ToolCall(call_id=call_id, method=method, args=list(args or ()), kwargs=dict(kwargs or {})))
            async with self.write_lock:
                self.writer.write(frame)
                sent = True
                await self.writer.drain()
            # Cancelling a miner await does not stop the accepted host operation.
            # Keep its slot until the host replies so replacement calls cannot
            # block the shared receive loop ahead of stream read/close controls.
            return await asyncio.shield(future)
        except BaseException:
            if not sent:
                future.cancel()
            raise

    async def upload_image(self, data: bytes, request: ImageUploadRequest) -> ImageReference:
        # Keep one accepted upload alive on caller cancellation, including its
        # writer lock and slot. The host deadline still terminates the worker.
        await self.upload_slot.acquire()
        task = asyncio.create_task(self._upload_image(data, request))
        self.uploads.add(task)

        def completed(done: asyncio.Task[ImageReference]) -> None:
            self.uploads.discard(done)
            self.upload_slot.release()
            if not done.cancelled():
                done.exception()

        task.add_done_callback(completed)
        return await asyncio.shield(task)

    async def _upload_image(self, data: bytes, request: ImageUploadRequest) -> ImageReference:
        async with self.slots:
            call_id = self.next_call
            self.next_call += 1
            future = asyncio.get_running_loop().create_future()
            self.calls[call_id] = future
            try:
                async with self.write_lock:
                    try:
                        self.writer.write(encode(ImageUpload(call_id=call_id, request=request)))
                        self.writer.write(b"I" + struct.pack(">Q", len(data)))
                        self.writer.write(data)
                        await self.writer.drain()
                    except BaseException:
                        # A partially sent payload makes this connection unusable.
                        self.writer.close()
                        raise
                return ImageReference.model_validate(await future)
            finally:
                self.calls.pop(call_id, None)

    async def invoke_llm_chat_stream(self, *, kwargs: Mapping[str, Any]) -> WorkerToolStream:
        await self.slots.acquire()
        call_id = self.next_call
        self.next_call += 1

        def release() -> None:
            self.streams.pop(call_id, None)
            self.slots.release()

        stream = WorkerToolStream(call_id, self._send_stream_control, release)
        self.streams[call_id] = stream
        sent = False
        try:
            frame = encode(ToolCall(call_id=call_id, method="llm_chat", args=[], kwargs=dict(kwargs)))
            async with self.write_lock:
                self.writer.write(frame)
                sent = True
                await self.writer.drain()
            await asyncio.shield(stream.opened)
            return stream
        except BaseException:
            if not sent:
                release()
                raise
            await stream.aclose()
            # A cancelled opening can receive an error while closure is being joined.
            if stream.opened.done() and not stream.opened.cancelled():
                stream.opened.exception()
            raise

    async def _send_stream_control(self, control: ToolStreamRead | ToolStreamClose) -> None:
        async with self.write_lock:
            stream = self.streams[control.call_id]
            if isinstance(control, ToolStreamRead) and stream.closing:
                return
            await send(self.writer, control)

    async def receive(self) -> None:
        try:
            while True:
                reply = HOST_REPLY.validate_python(load_json(await read_frame(self.reader)))
                if isinstance(reply, StreamReply):
                    stream = self.streams.get(reply.call_id)
                    if stream is not None:
                        stream.receive(reply)
                    continue
                future = self.calls.get(reply.call_id)
                if future is not None and not future.done():
                    if reply.error is not None:
                        future.set_exception(ToolInvocationError(reply.error))
                    else:
                        future.set_result(reply.result)
        except Exception as exc:
            for future in self.calls.values():
                if not future.done():
                    future.set_exception(exc)
            for stream in tuple(self.streams.values()):
                stream.disconnect(exc)


def initialize_module(code: types.CodeType, path: str) -> WorkerError | None:
    """Initialize in the query child, before a harness event loop is running."""
    try:
        # Match runpy.run_path's script namespace without compiling a second time.
        module = types.ModuleType("<run_path>")
        module.__dict__.update(__file__=path, __cached__=None, __loader__=None, __package__="", __spec__=None)
        sys.modules["<run_path>"] = module
        sys.argv[0] = path
        exec(code, module.__dict__)  # noqa: S102 — only in the isolated query child
    except BaseException as exc:
        return _miner_error("PreloadFailed", exc)
    return None


def _miner_error(phase: str, exc: BaseException) -> WorkerError:
    # Do not call miner-controlled __str__/__repr__ or overridden attribute access.
    args = cast(types.GetSetDescriptorType, vars(BaseException)["args"]).__get__(exc)
    message = args[0][:65536] if args and type(args[0]) is str else "miner exception (details unavailable)"
    name = str.__str__(cast(types.GetSetDescriptorType, vars(type)["__name__"]).__get__(type(exc)))
    return WorkerError(code=phase, exception=name[:256], message=message)


@dataclass
class _WorkerOutcome:
    fatal: asyncio.Future[WorkerError]
    committed: bool = False
    phase: str = "PreloadFailed"

    def fail(self, exc: BaseException) -> None:
        if not self.committed and not self.fatal.done():
            self.fatal.set_result(_miner_error(self.phase, exc))


async def run_query(channel: socket.socket, preload_failure: WorkerError | None, outcome: _WorkerOutcome) -> None:
    channel.setblocking(False)
    reader, writer = await asyncio.open_connection(sock=channel)
    receiver = None
    invocation = None
    invoker: ConnectionInvoker | None = None
    try:
        request = Invocation.model_validate(load_json(await read_frame(reader)))
        if preload_failure is not None:
            result = QueryResult(error=preload_failure)
        else:
            outcome.phase = "MissingEntrypoint"
            func = get_entrypoint(request.entrypoint)
            outcome.phase = "UnhandledException"
            invoker = ConnectionInvoker(reader, writer)
            receiver = asyncio.create_task(invoker.receive())

            async def execute() -> Any:
                with bind_tool_invoker(invoker):
                    if request.entrypoint == "query":
                        return await func(
                            request=request.payload, context=ContextSnapshot.model_validate(request.context)
                        )
                    return await func(request=request.payload)

            invocation = asyncio.create_task(execute())
            await asyncio.wait((invocation, outcome.fatal), return_when=asyncio.FIRST_COMPLETED)
            if outcome.fatal.done():
                result = QueryResult(error=outcome.fatal.result())
            else:
                value = invocation.result()
                if isinstance(value, BaseModel):
                    value = value.model_dump(mode="json")
                result = QueryResult(result=value)
    except BaseException as exc:
        result = QueryResult(error=_miner_error(outcome.phase, exc))

    try:
        # Encoding can execute miner code through serialization. Normalize that failure too.
        try:
            frame = encode(result)
        except BaseException as exc:
            frame = encode(QueryResult(error=_miner_error(outcome.phase, exc)))
        # Wait for any accepted binary frame before committing terminal output.
        async with invoker.write_lock if invoker is not None else asyncio.Lock():
            if outcome.fatal.done():
                frame = encode(QueryResult(error=outcome.fatal.result()))
            writer.write(frame)
            outcome.committed = True
            await writer.drain()
        # Late replies must not destroy an already committed terminal result.
        if receiver is None:
            receiver = asyncio.create_task(ConnectionInvoker(reader, writer).receive())
        await receiver
    finally:
        # The supervisor terminates this process after settling accepted tools.
        # Never join arbitrary miner tasks, which can suppress cancellation.
        if invocation is not None:
            if invocation.done() and not invocation.cancelled():
                invocation.exception()
            else:
                invocation.cancel()
        if receiver is not None:
            receiver.cancel()
        writer.close()


_BLOCKED_FLAT_FALLBACK_IMPORT_ROOTS = frozenset({"pypdfium2", "pypdfium2_raw", "PIL"})
PRE_EXEC_INFRA_EXIT_CODE = 125


class _BlockedImportFinder(importlib.abc.MetaPathFinder):
    def __init__(self, blocked_roots: frozenset[str]) -> None:
        self._blocked_roots = blocked_roots

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: types.ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        del path, target
        root = fullname.partition(".")[0]
        if root in self._blocked_roots:
            raise ModuleNotFoundError(
                f"module {fullname!r} is disabled without per-query cgroup isolation",
                name=fullname,
            )
        return None


def _should_allow_pdf_wheels(*, has_cgroup_fd: bool) -> bool:
    return os.getenv(EVALUATION_RESOURCE_POLICY_ENV) != "1" or has_cgroup_fd


def install_flat_fallback_pdf_import_guard() -> None:
    """Block accidental imports of bundled PDF rendering wheels in flat-cgroup fallback mode."""
    for name in tuple(sys.modules):
        if name.partition(".")[0] in _BLOCKED_FLAT_FALLBACK_IMPORT_ROOTS:
            sys.modules.pop(name, None)
    sys.meta_path.insert(0, _BlockedImportFinder(_BLOCKED_FLAT_FALLBACK_IMPORT_ROOTS))


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        written += os.write(fd, view[written:])


def _log_pre_exec_failure(exc: BaseException) -> None:
    message = f"sandbox worker pre-exec setup failed: {type(exc).__name__}: {exc}\n".encode("utf-8", errors="replace")
    with contextlib.suppress(OSError):
        os.write(2, message)


def child_main(
    fds: list[int],
    code: types.CodeType,
    path: str,
    workspace: str | None = None,
    *,
    allow_pdf_wheels: bool = True,
) -> None:
    try:
        channel_fd, stdout_fd, stderr_fd = fds
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        for value in os.listdir("/proc/self/fd"):
            fd = int(value)
            if fd not in (channel_fd, 1, 2):
                with contextlib.suppress(OSError):
                    os.close(fd)
        # Both layers must be unbuffered: os._exit deliberately skips Python cleanup.
        sys.stdout = io.TextIOWrapper(
            os.fdopen(1, "wb", buffering=0, closefd=False), encoding="utf-8", errors="replace", write_through=True
        )
        sys.stderr = io.TextIOWrapper(
            os.fdopen(2, "wb", buffering=0, closefd=False), encoding="utf-8", errors="replace", write_through=True
        )
        restrict_worker()
        if not allow_pdf_wheels:
            install_flat_fallback_pdf_import_guard()
        if workspace is not None:
            os.chdir(workspace)
            for name in ("TMPDIR", "TEMP", "TMP"):
                os.environ[name] = workspace
            tempfile.tempdir = None
            if tempfile.gettempdir() != workspace:
                raise OSError("query temporary directory is unavailable")
        # Signal trusted setup completion before any miner code executes.
        _write_all(channel_fd, encode(WorkerReady()))
    except BaseException as exc:
        _log_pre_exec_failure(exc)
        os._exit(PRE_EXEC_INFRA_EXIT_CODE)
    try:
        preload_failure = initialize_module(code, path)
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        outcome = _WorkerOutcome(loop.create_future())
        query = loop.create_task(run_query(socket.socket(fileno=channel_fd), preload_failure, outcome))
        while not query.done():
            try:
                loop.run_until_complete(query)
            except (SystemExit, KeyboardInterrupt) as exc:
                outcome.fail(exc)
        query.result()
    finally:
        # No asyncio.run shutdown: miner tasks may suppress cancellation forever.
        os._exit(0)


def _activate_gate(gate: int) -> None:
    try:
        # A child can exit before activation (for example, pre-exec
        # cgroup failure); keep the shared compiler alive for peers.
        with contextlib.suppress(BrokenPipeError):
            os.write(gate, b"1")
    finally:
        os.close(gate)


def main() -> None:
    control = socket.socket(fileno=int(sys.argv[1]))
    path = sys.argv[2]
    protect_process()
    started = time.monotonic()
    try:
        source = Path(path).read_bytes()
        code = compile(source, path, "exec", dont_inherit=True)
        del source
    except Exception as exc:
        failure = "PreloadInfrastructureFailed" if isinstance(exc, OSError) else "PreloadFailed"
        control.send(
            json.dumps({"kind": "failed", "code": failure, "exception": type(exc).__name__, "error": str(exc)}).encode()
        )
        return
    control.send(json.dumps({"kind": "ready", "compile_seconds": time.monotonic() - started}).encode())
    children: dict[str, int] = {}
    gates: dict[str, int] = {}
    try:
        while True:
            for key, pid in list(children.items()):
                exited, status = os.waitpid(pid, os.WNOHANG)
                if exited:
                    children.pop(key)
                    if key in gates:
                        os.close(gates.pop(key))
                    control.send(json.dumps({"kind": "exited", "id": key, "status": status}).encode())
            if not select.select([control], [], [], 0.02)[0]:
                continue
            data, ancillary, _flags, _address = control.recvmsg(4096, socket.CMSG_SPACE(4 * array.array("i").itemsize))
            if not data:
                return
            command = json.loads(data)
            if command["kind"] == "stop":
                return
            if command["kind"] == "activate":
                gate = gates.pop(command["id"], None)
                if gate is not None:
                    _activate_gate(gate)
                continue
            fds: list[int] = []
            for level, kind, payload in ancillary:
                if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                    received = array.array("i")
                    received.frombytes(payload)
                    fds.extend(received)
            if command["kind"] != "fork" or len(fds) not in (3, 4):
                raise RuntimeError("invalid trusted compiler command")
            has_cgroup_fd = len(fds) == 4
            allow_pdf_wheels = _should_allow_pdf_wheels(has_cgroup_fd=has_cgroup_fd)
            gate_read, gate_write = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(gate_write)
                try:
                    if has_cgroup_fd:
                        cgroup_fd = fds.pop()
                        try:
                            if os.write(cgroup_fd, b"0") != 1:
                                os._exit(PRE_EXEC_INFRA_EXIT_CODE)
                        except OSError:
                            os._exit(PRE_EXEC_INFRA_EXIT_CODE)
                        finally:
                            with contextlib.suppress(OSError):
                                os.close(cgroup_fd)
                    if os.read(gate_read, 1) != b"1":
                        os._exit(0)
                finally:
                    os.close(gate_read)
                child_main(fds, code, path, command.get("workspace"), allow_pdf_wheels=allow_pdf_wheels)
            os.close(gate_read)
            gates[command["id"]] = gate_write
            for fd in fds:
                os.close(fd)
            children[command["id"]] = pid
            pidfd = open_process_handle(pid)
            try:
                control.sendmsg(
                    [json.dumps({"kind": "spawned", "id": command["id"], "pid": pid}).encode()],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [pidfd]))],
                )
            finally:
                os.close(pidfd)

    finally:
        for gate in gates.values():
            os.close(gate)
        for pid in children.values():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        for pid in children.values():
            os.waitpid(pid, 0)
        control.close()


if __name__ == "__main__":
    main()
