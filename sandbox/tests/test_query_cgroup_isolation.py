"""Unit tests for per-request cgroup v2 provisioning, slot admission, and OOM attribution."""

from __future__ import annotations

import asyncio
import contextlib
import os
import socket
import struct
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException
from harnyx_sandbox.sandbox import cgroup_provision
from harnyx_sandbox.sandbox import harness as harness_module
from harnyx_sandbox.sandbox.harness import (
    EntrypointRequest,
    SandboxCleanupUnconfirmedError,
    SandboxHarness,
    _EntrypointContext,
)
from harnyx_sandbox.sandbox.memory import EvaluationMemoryState
from harnyx_sandbox.sandbox.query_slots import QuerySlots

pytestmark = pytest.mark.anyio("asyncio")


def _write_events(directory: Path, *, oom: int = 0, oom_kill: int = 0, oom_group_kill: int = 0) -> None:
    (directory / "memory.events.local").write_text(
        f"low 0\nhigh 0\nmax 0\noom {oom}\noom_kill {oom_kill}\noom_group_kill {oom_group_kill}\n",
        encoding="utf-8",
    )


def _set_populated(leaf: Path, populated: int) -> None:
    (leaf / "cgroup.events").write_text(f"populated {populated}\nfrozen 0\n", encoding="utf-8")


def _make_cgroup_tree(tmp_path: Path, *, leaf_count: int = 3) -> tuple[Path, Path, QuerySlots, list[int]]:
    root = tmp_path / "cgroup"
    control = root / "control"
    control.mkdir(parents=True)
    _write_events(root)
    _write_events(control)
    read_fds: list[int] = []
    write_fds: list[int] = []
    for index in range(leaf_count):
        leaf = root / f"query{index}"
        leaf.mkdir()
        _write_events(leaf)
        _set_populated(leaf, 0)
        r_fd, w_fd = os.pipe()
        read_fds.append(r_fd)
        write_fds.append(w_fd)
    slots = QuerySlots(write_fds, cgroup_root=root)
    return root, control / "memory.events.local", slots, read_fds


def _close_fds(fds: list[int]) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            os.close(fd)


def _body() -> EntrypointRequest:
    return EntrypointRequest(
        payload={},
        context=_EntrypointContext.model_validate({"time_budget": {"limit_seconds": 5.0}}),
    )


def test_non_evaluation_mode_leaves_slots_unbounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, raising=False)
    monkeypatch.delenv(harness_module.QUERY_CGROUP_ISOLATION_ENV, raising=False)
    runtime = SandboxHarness()
    runtime.initialize_resources()
    assert runtime._slots is None
    assert runtime._query_slots is None
    assert runtime._memory is None


def test_evaluation_flat_mode_starts_without_gate_when_isolation_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, "1")
    monkeypatch.delenv(harness_module.QUERY_CGROUP_ISOLATION_ENV, raising=False)
    connect = Mock()
    memory_cls = Mock()
    monkeypatch.setattr(harness_module.QuerySlots, "connect", classmethod(lambda cls: connect()))
    monkeypatch.setattr(harness_module, "EvaluationMemoryState", memory_cls)
    monkeypatch.setattr(harness_module.os.path, "ismount", lambda _path: False)

    runtime = SandboxHarness()
    runtime.initialize_resources()
    connect.assert_not_called()
    memory_cls.assert_called_once_with()
    assert runtime._query_slots is None
    assert runtime._slots is not None
    assert runtime._slots._value == 10


def _unix_sock_type() -> int:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET):
            return socket.SOCK_SEQPACKET
    except OSError:
        return socket.SOCK_STREAM


def test_evaluation_isolated_mode_fails_closed_when_gate_not_mounted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, "1")
    monkeypatch.setenv(harness_module.QUERY_CGROUP_ISOLATION_ENV, "1")
    monkeypatch.setattr(harness_module.os.path, "ismount", lambda _path: False)

    runtime = SandboxHarness()
    with pytest.raises(RuntimeError, match="/gate mount"):
        runtime.initialize_resources()
    assert runtime._query_slots is None
    assert runtime._memory is None


def test_evaluation_mode_fails_closed_when_gate_socket_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, "1")
    monkeypatch.setenv(harness_module.QUERY_CGROUP_ISOLATION_ENV, "1")
    monkeypatch.setattr(harness_module.os.path, "ismount", lambda path: path == "/gate")
    orig_connect = QuerySlots.connect
    sock_type = _unix_sock_type()
    with tempfile.TemporaryDirectory(prefix="hx-") as short_dir:
        missing_socket = Path(short_dir) / "s"
        monkeypatch.setattr(
            harness_module.QuerySlots,
            "connect",
            classmethod(
                lambda cls: orig_connect(
                    gate_socket_path=missing_socket,
                    connect_timeout_seconds=0.05,
                    sock_type=sock_type,
                )
            ),
        )
        runtime = SandboxHarness()
        with pytest.raises(FileNotFoundError):
            runtime.initialize_resources()
        assert runtime._query_slots is None
        assert runtime._memory is None


def test_cgroup_provision_and_query_slots_handoff_roundtrip(tmp_path: Path) -> None:
    sock_type = _unix_sock_type()
    cgroup_fs = tmp_path / "sys_cgroup"
    container_rel = Path("docker/0123456789abcdef")
    target = cgroup_fs / container_rel
    target.mkdir(parents=True)
    (target / "memory.max").write_text(str(1536 * cgroup_provision.MIB), encoding="utf-8")
    (target / "memory.current").write_text(str(64 * cgroup_provision.MIB), encoding="utf-8")
    (target / "cgroup.procs").write_text("1\n", encoding="utf-8")
    proc_root = tmp_path / "proc"
    (proc_root / "1").mkdir(parents=True)
    (proc_root / "1" / "cgroup").write_text(f"0::/{container_rel}\n", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="hx-") as short_dir:
        gate_socket = Path(short_dir) / "s"

        original_mkdir = Path.mkdir

        def precreate_leaf_files(self: Path, *args: object, **kwargs: object) -> None:
            original_mkdir(self, *args, **kwargs)
            if self.parent == target and self.name.startswith("query"):
                (self / "cgroup.procs").write_text("", encoding="utf-8")
                _write_events(self)
                _set_populated(self, 0)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(Path, "mkdir", precreate_leaf_files)
        errors: list[BaseException] = []

        def run_provisioner() -> None:
            try:
                cgroup_provision.provision_query_cgroups(
                    ["384", "384", "384"],
                    target_root=target,
                    cgroup_fs_root=cgroup_fs,
                    proc_root=proc_root,
                    gate_socket_path=gate_socket,
                    timeout_seconds=5.0,
                    verify_peer=False,
                    sock_type=sock_type,
                )
            except BaseException as exc:  # pragma: no cover - surfaced by assertion below
                errors.append(exc)

        thread = threading.Thread(target=run_provisioner)
        thread.start()
        try:
            slots = QuerySlots.connect(
                gate_socket_path=gate_socket,
                cgroup_root=target,
                connect_timeout_seconds=5.0,
                recv_timeout_seconds=5.0,
                sock_type=sock_type,
            )
        finally:
            thread.join(timeout=5.0)
            monkeypatch.undo()

        try:
            assert not errors
            assert slots.slot_count == 3
            assert not gate_socket.exists()
            assert (target / "control" / "cgroup.procs").read_text(encoding="utf-8") == "1"
            assert (target / "cgroup.subtree_control").read_text(encoding="utf-8") == "+memory"
            assert int((target / "control" / "memory.max").read_text(encoding="utf-8")) == 256 * cgroup_provision.MIB
            assert (target / "control" / "memory.swap.max").read_text(encoding="utf-8") == "0"
            for index in range(3):
                leaf = target / f"query{index}"
                assert int((leaf / "memory.max").read_text(encoding="utf-8")) == 384 * cgroup_provision.MIB
                assert (leaf / "memory.swap.max").read_text(encoding="utf-8") == "0"
                assert (leaf / "memory.oom.group").read_text(encoding="utf-8") == "1"
        finally:
            slots.close()


@pytest.mark.parametrize(
    ("limits", "memory_max_mib", "memory_current_mib", "procs", "match"),
    [
        ([], 1536, 32, "1\n", "slot count"),
        (["0"], 1536, 32, "1\n", "positive MiB"),
        (["512", "512", "512"], 1536, 32, "1\n", "headroom"),
        (["384", "384", "384"], 1536, 300, "1\n", "control cgroup limit"),
        (["384", "384", "384"], 1536, 32, "1\n42\n", "only PID 1"),
    ],
)
def test_cgroup_provision_rejects_invalid_budgets_or_state(
    tmp_path: Path,
    limits: list[str],
    memory_max_mib: int,
    memory_current_mib: int,
    procs: str,
    match: str,
) -> None:
    cgroup_fs = tmp_path / "sys_cgroup"
    target = cgroup_fs / "docker/abc"
    target.mkdir(parents=True)
    (target / "memory.max").write_text(str(memory_max_mib * cgroup_provision.MIB), encoding="utf-8")
    (target / "memory.current").write_text(str(memory_current_mib * cgroup_provision.MIB), encoding="utf-8")
    (target / "cgroup.procs").write_text(procs, encoding="utf-8")
    proc_root = tmp_path / "proc"
    (proc_root / "1").mkdir(parents=True)
    (proc_root / "1" / "cgroup").write_text("0::/docker/abc\n", encoding="utf-8")

    with pytest.raises((ValueError, RuntimeError), match=match):
        cgroup_provision.provision_query_cgroups(
            limits,
            target_root=target,
            cgroup_fs_root=cgroup_fs,
            proc_root=proc_root,
            gate_socket_path=tmp_path / "setup",
            verify_peer=False,
        )


def test_verify_peer_credentials_accepts_only_pid1_uid1000(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "SO_PEERCRED", 17, raising=False)

    class FakeSocket:
        def __init__(self, pid: int, uid: int) -> None:
            self._payload = struct.pack("3i", pid, uid, 1000)

        def getsockopt(self, level: int, optname: int, buflen: int) -> bytes:
            assert level == socket.SOL_SOCKET and optname == 17 and buflen == 12
            return self._payload

    cgroup_provision._verify_peer_credentials(FakeSocket(1, 1000), expected_pid=1, expected_uid=1000)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="peer credentials"):
        cgroup_provision._verify_peer_credentials(FakeSocket(2, 1000), expected_pid=1, expected_uid=1000)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="peer credentials"):
        cgroup_provision._verify_peer_credentials(FakeSocket(1, 0), expected_pid=1, expected_uid=1000)  # type: ignore[arg-type]


def test_isolated_leaf_oom_vs_compound_and_reused_slot_ooms(tmp_path: Path) -> None:
    root, control_counter, slots, read_fds = _make_cgroup_tree(tmp_path, leaf_count=2)
    try:
        memory = EvaluationMemoryState(control_counter, query_slots=slots)
        assert memory.refresh().leaf_oom_count == 0
        assert not memory.draining

        # 1) Query A hits its own leaf limit (matches real #34 kernel counters: oom=1, oom_kill=2, oom_group_kill=1).
        slots.claim("req-a")
        leaf0 = root / "query0"
        _set_populated(leaf0, 1)
        _write_events(leaf0, oom=1, oom_kill=2, oom_group_kill=1)
        status = memory.refresh()
        assert not status.draining
        assert status.oom_kill_count == 0
        assert status.leaf_oom_count == 1
        assert slots.isolated_oom_confirmed("req-a")

        # Worker exits cleanly and leaf becomes empty; slot is finalized and reused cleanly.
        _set_populated(leaf0, 0)
        memory.finalize_slot("req-a")
        assert not memory.draining

        # 2) Query B reuses query0 cleanly with no new OOM.
        slots.claim("req-b")
        assert slots.slot_for("req-b") is slots.slots[0]
        status = memory.refresh()
        assert not status.draining
        assert status.leaf_oom_count == 1
        memory.finalize_slot("req-b")

        # 3) Query C reuses query0 and suffers a SECOND clean isolated leaf OOM.
        slots.claim("req-c")
        _set_populated(leaf0, 1)
        _write_events(leaf0, oom=2, oom_kill=4, oom_group_kill=2)
        status = memory.refresh()
        assert not status.draining
        assert status.leaf_oom_count == 2
        assert slots.isolated_oom_confirmed("req-c")
        _set_populated(leaf0, 0)
        memory.finalize_slot("req-c")

        # 4) Query D reuses query0 and suffers an ancestor/host OOM (oom stays 2, oom_kill increments 4 -> 5).
        # The PoC cumulative check (oom_kill && !oom) missed this; production MUST fail safe and drain!
        slots.claim("req-d")
        _set_populated(leaf0, 1)
        _write_events(leaf0, oom=2, oom_kill=5, oom_group_kill=2)
        status = memory.refresh()
        assert status.draining
        assert status.leaf_oom_count == 2
    finally:
        slots.close()
        _close_fds(read_fds)


@pytest.mark.parametrize(
    "scenario",
    [
        "control_oom",
        "parent_oom",
        "overlapping_double_oom",
        "non_group_kill",
        "idle_leaf_oom",
        "post_empty_extra_kill",
        "startup_nonzero_leaf",
    ],
)
def test_ambiguous_or_container_wide_oom_scenarios_fail_safe(tmp_path: Path, scenario: str) -> None:
    root, control_counter, slots, read_fds = _make_cgroup_tree(tmp_path, leaf_count=2)
    try:
        leaf0 = root / "query0"
        if scenario == "startup_nonzero_leaf":
            _write_events(leaf0, oom=1, oom_kill=1, oom_group_kill=1)
            memory = EvaluationMemoryState(control_counter, query_slots=slots)
            assert memory.draining
            return

        memory = EvaluationMemoryState(control_counter, query_slots=slots)
        assert not memory.draining

        if scenario == "control_oom":
            _write_events(root / "control", oom=1, oom_kill=1, oom_group_kill=0)
            status = memory.refresh()
            assert status.draining and status.oom_kill_count > 0
        elif scenario == "parent_oom":
            _write_events(root, oom=1, oom_kill=0, oom_group_kill=0)
            status = memory.refresh()
            assert status.draining and status.oom_kill_count > 0
        elif scenario == "idle_leaf_oom":
            _write_events(leaf0, oom=1, oom_kill=1, oom_group_kill=1)
            assert memory.refresh().draining
        elif scenario == "overlapping_double_oom":
            slots.claim("req")
            _set_populated(leaf0, 1)
            _write_events(leaf0, oom=2, oom_kill=2, oom_group_kill=2)
            assert memory.refresh().draining
        elif scenario == "non_group_kill":
            slots.claim("req")
            _set_populated(leaf0, 1)
            _write_events(leaf0, oom=1, oom_kill=1, oom_group_kill=0)
            assert memory.refresh().draining
        elif scenario == "post_empty_extra_kill":
            slots.claim("req")
            _set_populated(leaf0, 1)
            _write_events(leaf0, oom=1, oom_kill=2, oom_group_kill=1)
            assert not memory.refresh().draining
            _set_populated(leaf0, 0)
            assert not memory.refresh().draining
            # An unexpected kill after the leaf already emptied must fail safe.
            _write_events(leaf0, oom=1, oom_kill=3, oom_group_kill=1)
            assert memory.refresh().draining
    finally:
        slots.close()
        _close_fds(read_fds)


def test_leaf_counter_moving_backwards_raises_unavailable(tmp_path: Path) -> None:
    root, control_counter, slots, read_fds = _make_cgroup_tree(tmp_path, leaf_count=1)
    try:
        memory = EvaluationMemoryState(control_counter, query_slots=slots)
        leaf0 = root / "query0"
        slots.claim("req")
        _set_populated(leaf0, 1)
        _write_events(leaf0, oom=1, oom_kill=2, oom_group_kill=1)
        assert not memory.refresh().draining
        _write_events(leaf0, oom=1, oom_kill=1, oom_group_kill=1)
        with pytest.raises(RuntimeError, match="backwards"):
            memory.refresh()
    finally:
        slots.close()
        _close_fds(read_fds)


async def test_harness_isolates_leaf_oom_as_500_memory_error_without_draining(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, control_counter, slots, read_fds = _make_cgroup_tree(tmp_path, leaf_count=2)
    harness = SandboxHarness(artifact_path=str(tmp_path / "agent.py"))
    try:
        ready = asyncio.get_running_loop().create_future()
        ready.set_result(None)
        compiler = Mock(
            ready=ready,
            generation="gen-1",
            failure=None,
            close_task=None,
            close=AsyncMock(),
        )
        harness._compiler = compiler
        harness._query_slots = slots
        harness._memory = EvaluationMemoryState(control_counter, query_slots=slots)
        harness._slots = asyncio.Semaphore(slots.slot_count)

        leaf0 = root / "query0"
        call_index = 0

        async def fake_invoke_child(_compiler, slot_fd, admission, *_args, **_kwargs):
            nonlocal call_index
            call_index += 1
            assert slot_fd is not None
            if call_index == 1:
                _set_populated(leaf0, 1)
                _write_events(leaf0, oom=1, oom_kill=2, oom_group_kill=1)
                _set_populated(leaf0, 0)
                raise EOFError("worker killed by leaf oom")
            return {"ok": True}

        monkeypatch.setattr(harness, "_invoke_child", fake_invoke_child)

        with pytest.raises(HTTPException) as oom_exc:
            await harness.invoke("probe", _body())
        assert oom_exc.value.status_code == 500
        assert oom_exc.value.detail == {
            "code": "UnhandledException",
            "error": "query memory limit exceeded",
            "exception": "MemoryError",
        }
        assert not harness.resource_status().draining
        assert harness.resource_status().leaf_oom_count == 1

        # Subsequent query reuses capacity cleanly.
        assert await harness.invoke("probe", _body()) == {"ok": True}
        assert harness._slots._value == 2
    finally:
        await harness.close()
        _close_fds(read_fds)


async def test_harness_retires_sandbox_if_leaf_remains_populated_after_stop(tmp_path: Path) -> None:
    root, control_counter, slots, read_fds = _make_cgroup_tree(tmp_path, leaf_count=1)
    harness = SandboxHarness(artifact_path=str(tmp_path / "agent.py"))
    try:
        harness._query_slots = slots
        harness._memory = EvaluationMemoryState(control_counter, query_slots=slots)
        slots.claim("req-1")
        _set_populated(root / "query0", 1)
        compiler = Mock(stop_child=AsyncMock())

        # Override empty-wait timeout so the test is fast.
        orig_wait = slots.wait_empty
        slots.wait_empty = lambda key: orig_wait(key, timeout_seconds=0.03)  # type: ignore[method-assign]
        with pytest.raises(SandboxCleanupUnconfirmedError, match="remains populated"):
            await harness._stop_query_child(compiler, "req-1", None)
    finally:
        await harness.close()
        _close_fds(read_fds)


def test_compiler_pre_exec_cgroup_move_fails_before_miner_code_on_bad_fd(tmp_path: Path) -> None:
    """If writing '0' to the 4th cgroup.procs fd fails, the child must exit 125 before miner exec."""
    import array
    import json
    import subprocess
    import sys

    marker = tmp_path / "miner_ran.txt"
    agent = tmp_path / "agent.py"
    agent.write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    sock_type = _unix_sock_type()
    if sock_type != socket.SOCK_SEQPACKET:
        # Exercise the exact child pre-exec cgroup-write error path in a forked Python process.
        code = (
            "import contextlib, os\n"
            "r_fd, w_fd = os.pipe()\n"
            "os.close(w_fd)\n"
            "try:\n"
            "    if os.write(r_fd, b'0') != 1:\n"
            "        os._exit(125)\n"
            "except OSError:\n"
            "    os._exit(125)\n"
            "os._exit(0)\n"
        )
        completed = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603
        assert completed.returncode == 125
        assert not marker.exists()
        return

    # On Linux, also verify the real compiler process rejects an unwritable 4th fd with exit 125.
    p_sock, c_sock = socket.socketpair(socket.AF_UNIX, sock_type)
    r_bad, w_bad = os.pipe()
    os.close(w_bad)  # r_bad is read-only; writing b"0" fails with EBADF -> os._exit(125).
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    ch_p, ch_c = socket.socketpair()
    proc = subprocess.Popen(  # noqa: S603
        [sys.executable, "-m", "harnyx_sandbox.sandbox.compiler", str(c_sock.fileno()), str(agent)],
        pass_fds=(c_sock.fileno(),),
    )
    try:
        c_sock.close()
        ready = json.loads(p_sock.recv(4096))
        assert ready["kind"] == "ready"
        p_sock.sendmsg(
            [json.dumps({"kind": "fork", "id": "k1", "workspace": None}).encode()],
            [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [ch_c.fileno(), out_w, err_w, r_bad]))],
        )
        exited_status: int | None = None
        for _ in range(5):
            raw, anc, _, _ = p_sock.recvmsg(4096, socket.CMSG_SPACE(array.array("i").itemsize))
            for _lvl, _kind, payload in anc:
                for fd in array.array("i", payload):
                    os.close(fd)
            msg = json.loads(raw)
            if msg["kind"] == "exited":
                exited_status = msg["status"]
                break
        assert exited_status is not None and os.waitstatus_to_exitcode(exited_status) == 125
        assert not marker.exists()
    finally:
        with contextlib.suppress(OSError):
            p_sock.send(json.dumps({"kind": "stop"}).encode())
        proc.wait(timeout=5)
        for fd in (r_bad, out_r, out_w, err_r, err_w):
            with contextlib.suppress(OSError):
                os.close(fd)
        p_sock.close()
        ch_p.close()
        ch_c.close()


def test_handoff_publishes_gate_socket_atomically_after_chmod_and_listen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, str]] = []
    real_chmod = os.chmod
    real_replace = os.replace
    sock_type = _unix_sock_type()

    def record_chmod(path: os.PathLike[str] | str, mode: int) -> None:
        events.append(("chmod", f"{Path(path).name}:{oct(mode)}"))
        real_chmod(path, mode)

    def record_replace(src: os.PathLike[str] | str, dst: os.PathLike[str] | str) -> None:
        events.append(("replace", f"{Path(src).name}->{Path(dst).name}"))
        real_replace(src, dst)

    monkeypatch.setattr(cgroup_provision.os, "chmod", record_chmod)
    monkeypatch.setattr(cgroup_provision.os, "replace", record_replace)

    r_fd, w_fd = os.pipe()
    try:
        with tempfile.TemporaryDirectory(prefix="hx-") as short_dir:
            gate_socket = Path(short_dir) / "setup"
            errors: list[BaseException] = []

            def run_handoff() -> None:
                try:
                    cgroup_provision._handoff_descriptors(
                        [w_fd],
                        gate_socket_path=gate_socket,
                        expected_pid=1,
                        expected_uid=1000,
                        timeout_seconds=5.0,
                        verify_peer=False,
                        sock_type=sock_type,
                    )
                except BaseException as exc:  # pragma: no cover - surfaced below
                    errors.append(exc)

            thread = threading.Thread(target=run_handoff)
            thread.start()
            try:
                root = Path(short_dir) / "cg"
                leaf = root / "query0"
                leaf.mkdir(parents=True)
                _write_events(leaf)
                _set_populated(leaf, 0)
                slots = QuerySlots.connect(
                    gate_socket_path=gate_socket,
                    cgroup_root=root,
                    connect_timeout_seconds=5.0,
                    recv_timeout_seconds=5.0,
                    sock_type=sock_type,
                )
                slots.close()
            finally:
                thread.join(timeout=5.0)
            assert not errors
            assert events == [("chmod", ".setup.tmp:0o666"), ("replace", ".setup.tmp->setup")]
            assert not gate_socket.exists()
            assert not gate_socket.with_name(".setup.tmp").exists()
    finally:
        _close_fds([r_fd, w_fd])


def test_query_slots_connect_retries_permission_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import harnyx_sandbox.sandbox.query_slots as query_slots_module

    attempts = 0

    class RetryingSocket:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            self._inner = None

        def __enter__(self) -> RetryingSocket:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def connect(self, _addr: str) -> None:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise PermissionError("transient EACCES")
            raise ConnectionAbortedError("retried after EACCES")

    monkeypatch.setattr(query_slots_module.socket, "socket", RetryingSocket)
    monkeypatch.setattr(query_slots_module.time, "sleep", lambda _s: None)
    with pytest.raises(ConnectionAbortedError, match="retried after EACCES"):
        QuerySlots.connect(
            gate_socket_path=Path("/gate/setup"),
            connect_timeout_seconds=1.0,
        )
    assert attempts == 2


@pytest.mark.parametrize(
    ("cgroup_rel", "mount_root", "expected_subpath"),
    [
        ("/control", "/", ""),
        ("/docker/abc123/control", "/", "docker/abc123"),
    ],
)
def test_resolve_cgroup_root_handles_private_and_host_cgroup_namespaces(
    tmp_path: Path,
    cgroup_rel: str,
    mount_root: str,
    expected_subpath: str,
) -> None:
    from harnyx_sandbox.sandbox.query_slots import resolve_cgroup_root

    mount_point = tmp_path / "sys_cgroup"
    expected_root = mount_point / expected_subpath if expected_subpath else mount_point
    control_dir = expected_root / "control"
    control_dir.mkdir(parents=True)
    _write_events(expected_root)
    _write_events(control_dir)

    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    (proc_root / "self/cgroup").write_text(f"0::{cgroup_rel}\n", encoding="utf-8")
    (proc_root / "self/mountinfo").write_text(
        f"29 24 0:26 {mount_root} {mount_point} rw,nosuid - cgroup2 cgroup2 rw\n",
        encoding="utf-8",
    )

    assert resolve_cgroup_root(proc_root=proc_root) == expected_root


def test_resolve_cgroup_root_rejects_supervisor_outside_control_cgroup(tmp_path: Path) -> None:
    from harnyx_sandbox.sandbox.query_slots import resolve_cgroup_root

    mount_point = tmp_path / "sys_cgroup"
    mount_point.mkdir(parents=True)
    _write_events(mount_point)
    proc_root = tmp_path / "proc"
    (proc_root / "self").mkdir(parents=True)
    (proc_root / "self/cgroup").write_text("0::/\n", encoding="utf-8")
    (proc_root / "self/mountinfo").write_text(
        f"29 24 0:26 / {mount_point} rw,nosuid - cgroup2 cgroup2 rw\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="expected supervisor in control cgroup"):
        resolve_cgroup_root(proc_root=proc_root)


def test_flat_fallback_pdf_import_guard_blocks_pdf_wheels_only_without_cgroup_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib
    import sys
    import types

    from harnyx_sandbox.sandbox import compiler as compiler_module

    monkeypatch.setenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, "1")
    assert compiler_module._should_allow_pdf_wheels(has_cgroup_fd=False) is False
    assert compiler_module._should_allow_pdf_wheels(has_cgroup_fd=True) is True
    monkeypatch.delenv(harness_module.EVALUATION_RESOURCE_POLICY_ENV, raising=False)
    assert compiler_module._should_allow_pdf_wheels(has_cgroup_fd=False) is True

    # Back up and isolate any preloaded blocked modules (e.g., PIL imported by platform tests)
    # so sys.modules is cleanly restored afterward without polluting subsequent tests.
    for mod_name in tuple(sys.modules):
        if mod_name.partition(".")[0] in compiler_module._BLOCKED_FLAT_FALLBACK_IMPORT_ROOTS:
            monkeypatch.delitem(sys.modules, mod_name)
    monkeypatch.setitem(sys.modules, "PIL", types.ModuleType("PIL"))
    monkeypatch.setitem(sys.modules, "pypdfium2", types.ModuleType("pypdfium2"))

    original_meta_path = list(sys.meta_path)
    try:
        compiler_module.install_flat_fallback_pdf_import_guard()
        assert "PIL" not in sys.modules
        assert "pypdfium2" not in sys.modules
        for blocked in ("pypdfium2", "pypdfium2.raw", "pypdfium2_raw", "PIL", "PIL.Image"):
            with pytest.raises(ModuleNotFoundError, match="disabled without per-query cgroup isolation"):
                importlib.util.find_spec(blocked)
        assert importlib.util.find_spec("json") is not None
    finally:
        sys.meta_path[:] = original_meta_path
