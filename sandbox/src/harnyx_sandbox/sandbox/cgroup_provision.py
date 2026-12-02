"""One-shot cgroup v2 provisioner run inside the immutable sandbox image.

The launcher bind-mounts only the target container's cgroup at /target and a
dedicated rendezvous volume at /gate, with root UID, all capabilities dropped,
no network, read-only rootfs, and the target container's PID namespace.
"""

from __future__ import annotations

import array
import contextlib
import os
import socket
import struct
import sys
import time
from collections.abc import Sequence
from pathlib import Path

MIB = 1 << 20
MIN_HEADROOM_BYTES = 256 * MIB
MIN_PARENT_RESERVE_BYTES = 128 * MIB
PARENT_CURRENT_SLACK_BYTES = 32 * MIB
MIN_CONTROL_LIMIT_BYTES = 128 * MIB
MAX_QUERY_SLOTS = 10
DEFAULT_TARGET_ROOT = Path("/target")
DEFAULT_CGROUP_FS_ROOT = Path("/sys/fs/cgroup")
DEFAULT_PROC_ROOT = Path("/proc")
DEFAULT_GATE_SOCKET = Path("/gate/setup")
DEFAULT_EXPECTED_PEER_PID = 1
DEFAULT_EXPECTED_PEER_UID = 1000
DEFAULT_HANDOFF_TIMEOUT_SECONDS = 45.0


def _parse_limits_bytes(raw_limits_mib: Sequence[str]) -> list[int]:
    if not raw_limits_mib or len(raw_limits_mib) > MAX_QUERY_SLOTS:
        raise ValueError(f"query slot count must be between 1 and {MAX_QUERY_SLOTS}")
    limits: list[int] = []
    for raw in raw_limits_mib:
        mib = int(raw)
        if mib <= 0:
            raise ValueError(f"query memory limit must be positive MiB, got {mib}")
        limits.append(mib * MIB)
    return limits


def _read_cgroup_int(path: Path) -> int:
    raw = path.read_text(encoding="utf-8").strip()
    if raw == "max":
        raise RuntimeError(f"cgroup limit at {path} must be bounded, not max")
    value = int(raw)
    if value < 0:
        raise RuntimeError(f"cgroup value at {path} must be non-negative")
    return value


def _resolve_pid1_cgroup_path(proc_root: Path) -> Path:
    cgroup_lines = (proc_root / "1" / "cgroup").read_text(encoding="utf-8").splitlines()
    unified = [line[3:] for line in cgroup_lines if line.startswith("0::/")]
    if len(unified) != 1:
        raise RuntimeError("target PID 1 does not belong to a single unified cgroup v2")
    return Path(unified[0])


def _validate_target_cgroup(
    *,
    target_root: Path,
    cgroup_fs_root: Path,
    proc_root: Path,
    limits_bytes: Sequence[int],
) -> int:
    total_max = _read_cgroup_int(target_root / "memory.max")
    if sum(limits_bytes) + MIN_HEADROOM_BYTES > total_max:
        raise RuntimeError(
            "sum of query leaf memory limits leaves insufficient container headroom: "
            f"leaves={sum(limits_bytes)} total_max={total_max}"
        )
    procs = (target_root / "cgroup.procs").read_text(encoding="utf-8").split()
    if procs != ["1"]:
        raise RuntimeError(f"target cgroup must contain only PID 1 before provisioning, found {procs}")
    pid1_cgroup = _resolve_pid1_cgroup_path(proc_root)
    expected_path = cgroup_fs_root / pid1_cgroup.relative_to("/")
    if target_root.stat().st_ino != expected_path.stat().st_ino:
        raise RuntimeError("mounted /target cgroup inode does not match target container PID 1")
    return total_max


def _setup_hierarchy(*, target_root: Path, total_max: int, limits_bytes: Sequence[int]) -> list[int]:
    control = target_root / "control"
    control.mkdir()
    (control / "cgroup.procs").write_text("1", encoding="utf-8")
    (target_root / "cgroup.subtree_control").write_text("+memory", encoding="utf-8")

    # Residual first-touch charges can remain on the parent after moving PID 1.
    headroom = total_max - sum(limits_bytes)
    parent_current = _read_cgroup_int(target_root / "memory.current")
    parent_reserve = max(MIN_PARENT_RESERVE_BYTES, parent_current + PARENT_CURRENT_SLACK_BYTES)
    control_limit = headroom - parent_reserve
    if control_limit < MIN_CONTROL_LIMIT_BYTES:
        raise RuntimeError(
            f"control cgroup limit below minimum: control_limit={control_limit} "
            f"headroom={headroom} parent_reserve={parent_reserve}"
        )
    (control / "memory.max").write_text(str(control_limit), encoding="utf-8")
    (control / "memory.swap.max").write_text("0", encoding="utf-8")

    descriptors: list[int] = []
    try:
        for index, limit in enumerate(limits_bytes):
            leaf = target_root / f"query{index}"
            leaf.mkdir()
            (leaf / "memory.max").write_text(str(limit), encoding="utf-8")
            (leaf / "memory.swap.max").write_text("0", encoding="utf-8")
            (leaf / "memory.oom.group").write_text("1", encoding="utf-8")
            if _read_cgroup_int(leaf / "memory.max") != limit:
                raise RuntimeError(f"query{index} memory.max did not apply expected limit {limit}")
            if (leaf / "memory.oom.group").read_text(encoding="utf-8").strip() != "1":
                raise RuntimeError(f"query{index} memory.oom.group did not enable group OOM")
            descriptors.append(os.open(leaf / "cgroup.procs", os.O_WRONLY))
    except BaseException:
        for fd in descriptors:
            with contextlib.suppress(OSError):
                os.close(fd)
        raise
    return descriptors


def _verify_peer_credentials(client: socket.socket, *, expected_pid: int, expected_uid: int) -> None:
    so_peercred = getattr(socket, "SO_PEERCRED", None)
    if so_peercred is None:
        raise RuntimeError("SO_PEERCRED is unavailable on this platform")
    pid, uid, _gid = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, so_peercred, 12))
    if (pid, uid) != (expected_pid, expected_uid):
        raise RuntimeError(
            f"unexpected cgroup rendezvous peer credentials: pid={pid} uid={uid} "
            f"expected=({expected_pid}, {expected_uid})"
        )


def _handoff_descriptors(
    descriptors: Sequence[int],
    *,
    gate_socket_path: Path,
    expected_pid: int,
    expected_uid: int,
    timeout_seconds: float,
    verify_peer: bool = True,
    sock_type: int = socket.SOCK_SEQPACKET,
) -> None:
    tmp_socket_path = gate_socket_path.with_name(f".{gate_socket_path.name}.tmp")
    deadline = time.monotonic() + timeout_seconds
    with contextlib.suppress(FileNotFoundError):
        tmp_socket_path.unlink()
    with contextlib.suppress(FileNotFoundError):
        gate_socket_path.unlink()
    try:
        with socket.socket(socket.AF_UNIX, sock_type) as listener:
            listener.bind(str(tmp_socket_path))
            os.chmod(tmp_socket_path, 0o666)  # noqa: S103 - peer is authenticated via SO_PEERCRED
            listener.listen(1)
            os.replace(tmp_socket_path, gate_socket_path)
            listener.settimeout(0.5)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for sandbox supervisor on {gate_socket_path}")
                listener.settimeout(min(0.5, remaining))
                try:
                    client, _ = listener.accept()
                    break
                except TimeoutError:
                    continue
            with client:
                if verify_peer:
                    _verify_peer_credentials(client, expected_pid=expected_pid, expected_uid=expected_uid)
                client.sendmsg(
                    [bytes([len(descriptors)])],
                    [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", descriptors))],
                )
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp_socket_path.unlink()
        with contextlib.suppress(FileNotFoundError):
            gate_socket_path.unlink()


def provision_query_cgroups(
    raw_limits_mib: Sequence[str],
    *,
    target_root: Path = DEFAULT_TARGET_ROOT,
    cgroup_fs_root: Path = DEFAULT_CGROUP_FS_ROOT,
    proc_root: Path = DEFAULT_PROC_ROOT,
    gate_socket_path: Path = DEFAULT_GATE_SOCKET,
    expected_peer_pid: int = DEFAULT_EXPECTED_PEER_PID,
    expected_peer_uid: int = DEFAULT_EXPECTED_PEER_UID,
    timeout_seconds: float = DEFAULT_HANDOFF_TIMEOUT_SECONDS,
    verify_peer: bool = True,
    sock_type: int = socket.SOCK_SEQPACKET,
) -> None:
    """Create control and query leaf cgroups, then hand off write fds to PID 1."""
    limits_bytes = _parse_limits_bytes(raw_limits_mib)
    total_max = _validate_target_cgroup(
        target_root=target_root,
        cgroup_fs_root=cgroup_fs_root,
        proc_root=proc_root,
        limits_bytes=limits_bytes,
    )
    descriptors = _setup_hierarchy(target_root=target_root, total_max=total_max, limits_bytes=limits_bytes)
    try:
        _handoff_descriptors(
            descriptors,
            gate_socket_path=gate_socket_path,
            expected_pid=expected_peer_pid,
            expected_uid=expected_peer_uid,
            timeout_seconds=timeout_seconds,
            verify_peer=verify_peer,
            sock_type=sock_type,
        )
    finally:
        for fd in descriptors:
            with contextlib.suppress(OSError):
                os.close(fd)


def main(argv: Sequence[str] | None = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    provision_query_cgroups(args)


if __name__ == "__main__":  # pragma: no cover
    main()
