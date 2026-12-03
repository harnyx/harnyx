"""Sandbox option types shared across managers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Final

CONTROL_TOKEN_HEADER = "x-sandbox-control-token"  # noqa: S105
CONTROL_TOKEN_ENV = "SANDBOX_CONTROL_TOKEN"  # noqa: S105

DEFAULT_TOKEN_HEADER = "x-platform-token"  # noqa: S105
HOST_CONTAINER_URL_HEADER = "x-host-container-url"
DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB: Final[tuple[int, ...]] = (384, 384, 384)
MAX_QUERY_CGROUP_SLOTS: Final[int] = 10


@dataclass(frozen=True)
class BlockIOLimits:
    """Limits for one daemon-visible block device, independently per direction."""

    device: str
    iops: int
    bytes_per_second: int

    def __post_init__(self) -> None:
        if not self.device.startswith("/") or self.iops <= 0 or self.bytes_per_second <= 0:
            raise ValueError("block I/O requires an absolute device path and positive limits")


@dataclass(frozen=True)
class ReadonlyVolumeSubpathMount:
    """Expose one existing directory from a named volume as read-only."""

    source: str
    subpath: str
    target: str

    def __post_init__(self) -> None:
        subpath = PurePosixPath(self.subpath)
        target = PurePosixPath(self.target)
        if (
            not self.source
            or self.source.startswith("/")
            or any(character in self.source for character in ("/", ",", "="))
        ):
            raise ValueError("volume subpath mount requires a Docker named-volume source")
        if not self.subpath or subpath.is_absolute() or ".." in subpath.parts or "," in self.subpath:
            raise ValueError("volume subpath must be a non-empty relative path without parent traversal")
        if not target.is_absolute() or "," in self.target:
            raise ValueError("volume subpath target must be an absolute container path")


@dataclass(frozen=True)
class SandboxOptions:
    """Configuration for launching a sandbox container."""

    image: str
    container_name: str
    pull_policy: str = "always"
    host_port: int | None = 8000
    container_port: int = 8000
    env: Mapping[str, str] = field(default_factory=dict, repr=False)
    entrypoint: str | None = None
    command: Sequence[str] | None = None
    network: str | None = None
    host_container_url: str | None = None
    volumes: Sequence[tuple[str, str, str | None]] = field(default_factory=tuple)
    volume_subpath_mounts: Sequence[ReadonlyVolumeSubpathMount] = field(default_factory=tuple)
    working_dir: str | None = None
    extra_hosts: Sequence[tuple[str, str]] = field(default_factory=tuple)
    startup_delay_seconds: float = 0.0
    wait_for_healthz: bool = False
    healthz_path: str = "/healthz"
    healthz_timeout: float = 15.0
    stop_timeout_seconds: int | None = 5
    extra_args: tuple[str, ...] = field(default_factory=tuple)
    user: str | None = None
    seccomp_profile: str | None = None
    ulimits: Sequence[str] = field(default_factory=tuple)
    failure_diagnostics_dir: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    include_container_logs: bool = True
    block_io_limits: BlockIOLimits | None = None
    query_memory_limits_mib: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.query_memory_limits_mib is not None:
            if not (1 <= len(self.query_memory_limits_mib) <= MAX_QUERY_CGROUP_SLOTS):
                raise ValueError(
                    f"query_memory_limits_mib must contain between 1 and {MAX_QUERY_CGROUP_SLOTS} entries"
                )
            if any(limit <= 0 for limit in self.query_memory_limits_mib):
                raise ValueError("query_memory_limits_mib entries must be positive MiB")


__all__ = [
    "DEFAULT_EVALUATION_QUERY_MEMORY_LIMITS_MIB",
    "MAX_QUERY_CGROUP_SLOTS",
    "ReadonlyVolumeSubpathMount",
    "SandboxOptions",
    "DEFAULT_TOKEN_HEADER",
    "HOST_CONTAINER_URL_HEADER",
]
