"""Receive and manage write-only leaf cgroup.procs descriptors for query workers."""

from __future__ import annotations

import array
import contextlib
import os
import re
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_GATE_SOCKET = Path("/gate/setup")
DEFAULT_CGROUP_ROOT = Path("/sys/fs/cgroup")
MAX_QUERY_SLOTS = 10
DEFAULT_CONNECT_TIMEOUT_SECONDS = 50.0
DEFAULT_RECV_TIMEOUT_SECONDS = 5.0
DEFAULT_EMPTY_WAIT_SECONDS = 0.5


def _mount_path(value: str) -> Path:
    return Path(re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value))


def resolve_own_cgroup_dir(*, proc_root: Path = Path("/proc")) -> Path:
    """Resolve this process's cgroup v2 directory from /proc/self/cgroup and mountinfo."""
    membership = next(
        (line[3:] for line in (proc_root / "self/cgroup").read_text().splitlines() if line.startswith("0::")),
        None,
    )
    if membership is None:
        raise RuntimeError("evaluation requires cgroup v2 memory counters")
    for line in (proc_root / "self/mountinfo").read_text().splitlines():
        left, separator, right = line.partition(" - ")
        if not separator or right.split()[0] != "cgroup2":
            continue
        fields = left.split()
        mount_root, mount_point = _mount_path(fields[3]), _mount_path(fields[4])
        try:
            relative = Path(membership).relative_to(mount_root)
        except ValueError:
            continue
        candidate = mount_point / relative
        if (candidate / "memory.events.local").is_file():
            return candidate
    raise RuntimeError("own cgroup v2 memory.events.local is not visible")


def resolve_cgroup_root(*, proc_root: Path = Path("/proc")) -> Path:
    """Resolve the container cgroup root hosting control/ and query{i}/."""
    own_dir = resolve_own_cgroup_dir(proc_root=proc_root)
    if own_dir.name != "control":
        raise RuntimeError(f"expected supervisor in control cgroup, found {own_dir}")
    root = own_dir.parent
    if root == own_dir or not (root / "memory.events.local").is_file():
        raise RuntimeError(f"parent cgroup v2 memory.events.local is not visible at {root}")
    return root


@dataclass(frozen=True, slots=True)
class CgroupMemoryEvents:
    """Subset of cgroup v2 memory.events.local counters needed for OOM attribution."""

    oom: int
    oom_kill: int
    oom_group_kill: int


def read_memory_events(path: Path) -> CgroupMemoryEvents:
    """Parse required OOM counters from a cgroup v2 memory.events.local file."""
    counts = dict(line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return CgroupMemoryEvents(
        oom=int(counts["oom"]),
        oom_kill=int(counts["oom_kill"]),
        oom_group_kill=int(counts["oom_group_kill"]),
    )


def _is_leaf_populated(leaf_path: Path) -> bool:
    for line in (leaf_path / "cgroup.events").read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(" ")
        if key == "populated":
            if value == "0":
                return False
            if value == "1":
                return True
            raise RuntimeError(f"unexpected cgroup.events populated value: {value!r}")
    raise RuntimeError(f"cgroup.events missing populated field at {leaf_path}")


@dataclass(slots=True)
class LeafSlot:
    """Runtime tracking for one pre-provisioned query cgroup leaf."""

    index: int
    fd: int
    path: Path
    idle_baseline: CgroupMemoryEvents
    last_observed: CgroupMemoryEvents
    owner_key: str | None = None
    claim_baseline: CgroupMemoryEvents | None = None
    oom_confirmed: bool = False
    post_empty_kill: int | None = None
    anomalous: bool = False


class QuerySlots:
    """Own pre-provisioned query leaf cgroups and their write-only cgroup.procs fds."""

    def __init__(
        self,
        handles: Sequence[int],
        *,
        cgroup_root: Path = DEFAULT_CGROUP_ROOT,
    ) -> None:
        if not handles or len(handles) > MAX_QUERY_SLOTS:
            raise RuntimeError(f"expected between 1 and {MAX_QUERY_SLOTS} query slot handles, got {len(handles)}")
        self.cgroup_root = cgroup_root
        self.handles: tuple[int, ...] = tuple(handles)
        self._closed = False
        self._slots: list[LeafSlot] = []
        for index, fd in enumerate(self.handles):
            leaf_path = cgroup_root / f"query{index}"
            events = read_memory_events(leaf_path / "memory.events.local")
            self._slots.append(
                LeafSlot(
                    index=index,
                    fd=fd,
                    path=leaf_path,
                    idle_baseline=events,
                    last_observed=events,
                )
            )
        self._owners: dict[str, LeafSlot] = {}

    @classmethod
    def connect(
        cls,
        *,
        gate_socket_path: Path = DEFAULT_GATE_SOCKET,
        cgroup_root: Path | None = None,
        connect_timeout_seconds: float = DEFAULT_CONNECT_TIMEOUT_SECONDS,
        recv_timeout_seconds: float = DEFAULT_RECV_TIMEOUT_SECONDS,
        sock_type: int = socket.SOCK_SEQPACKET,
    ) -> QuerySlots:
        """Connect to the launcher's one-shot provisioner and receive leaf fds."""
        cmsg_flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
        handles = array.array("i")
        with socket.socket(socket.AF_UNIX, sock_type) as connection:
            deadline = time.monotonic() + connect_timeout_seconds
            while True:
                try:
                    connection.connect(str(gate_socket_path))
                    break
                except (ConnectionRefusedError, FileNotFoundError, PermissionError):
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.05)
            connection.settimeout(recv_timeout_seconds)
            cmsg_space = socket.CMSG_SPACE(MAX_QUERY_SLOTS * array.array("i").itemsize)
            count, ancillary, flags, _ = connection.recvmsg(1, cmsg_space, cmsg_flags)
            if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
                raise RuntimeError("truncated cgroup descriptor handoff from provisioner")
            if len(count) != 1:
                raise RuntimeError("empty cgroup descriptor count from provisioner")
            expected_count = count[0]
            if len(ancillary) != 1 or ancillary[0][:2] != (socket.SOL_SOCKET, socket.SCM_RIGHTS):
                raise RuntimeError("missing SCM_RIGHTS cgroup descriptors from provisioner")
            handles.frombytes(ancillary[0][2])
            if len(handles) != expected_count or not (1 <= len(handles) <= MAX_QUERY_SLOTS):
                for fd in handles:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                raise RuntimeError(
                    f"invalid cgroup descriptor count: expected={expected_count} received={len(handles)}"
                )
        try:
            resolved_root = cgroup_root if cgroup_root is not None else resolve_cgroup_root()
            return cls(tuple(handles), cgroup_root=resolved_root)
        except BaseException:
            for fd in handles:
                with contextlib.suppress(OSError):
                    os.close(fd)
            raise

    @property
    def slot_count(self) -> int:
        return len(self._slots)

    @property
    def slots(self) -> tuple[LeafSlot, ...]:
        return tuple(self._slots)

    def has_owner(self, key: str) -> bool:
        return key in self._owners

    def slot_for(self, key: str) -> LeafSlot | None:
        return self._owners.get(key)

    def is_populated(self, slot: LeafSlot) -> bool:
        return _is_leaf_populated(slot.path)

    def claim(self, key: str) -> int:
        """Reserve an unowned, kernel-empty leaf cgroup and anchor its invocation baseline."""
        if key in self._owners:
            raise RuntimeError(f"query slot already claimed for reservation {key}")
        for slot in self._slots:
            if slot.owner_key is None and not self.is_populated(slot):
                events = read_memory_events(slot.path / "memory.events.local")
                if events != slot.idle_baseline:
                    slot.anomalous = True
                slot.owner_key = key
                slot.claim_baseline = slot.idle_baseline
                slot.oom_confirmed = False
                slot.post_empty_kill = None
                self._owners[key] = slot
                return slot.fd
        raise RuntimeError("no empty cgroup leaf available for admitted query")

    def isolated_oom_confirmed(self, key: str) -> bool:
        slot = self._owners.get(key)
        return slot is not None and slot.oom_confirmed

    def wait_empty(self, key: str, *, timeout_seconds: float = DEFAULT_EMPTY_WAIT_SECONDS) -> bool:
        """Confirm that no process remains in the reservation's leaf cgroup."""
        slot = self._owners.get(key)
        if slot is None:
            return True
        deadline = time.monotonic() + timeout_seconds
        while True:
            if not self.is_populated(slot):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.01)

    def release(self, key: str, *, finalized_events: CgroupMemoryEvents) -> None:
        """Release leaf ownership after counter verification and empty confirmation."""
        slot = self._owners.pop(key, None)
        if slot is None:
            return
        slot.idle_baseline = finalized_events
        slot.last_observed = finalized_events
        slot.owner_key = None
        slot.claim_baseline = None
        slot.oom_confirmed = False
        slot.post_empty_kill = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self.handles:
            with contextlib.suppress(OSError):
                os.close(fd)


__all__ = [
    "CgroupMemoryEvents",
    "DEFAULT_CGROUP_ROOT",
    "DEFAULT_GATE_SOCKET",
    "LeafSlot",
    "MAX_QUERY_SLOTS",
    "QuerySlots",
    "read_memory_events",
    "resolve_cgroup_root",
    "resolve_own_cgroup_dir",
]
