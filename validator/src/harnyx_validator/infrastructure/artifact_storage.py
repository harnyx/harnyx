"""Validator-owned bounded storage around the shared sandbox lifecycle."""
from __future__ import annotations

import logging
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path, PurePosixPath
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, field_validator

from harnyx_commons.domain.competition_input import CompetitionInputDownload
from harnyx_commons.sandbox.docker import CgroupIsolationSetupError, DockerSandboxManager
from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxStartError
from harnyx_commons.sandbox.options import BlockIOLimits, SandboxOptions
from harnyx_commons.sandbox.state import resolve_artifact_state_mount
from harnyx_validator.infrastructure.artifact_storage_helper import (
    IMAGE_BYTES,
    SLOT_COUNT,
    ArtifactStorageExhaustedError,
    Reply,
    Request,
    RuntimeOwner,
    Slot,
)
from harnyx_validator.infrastructure.competition_inputs import VerifiedInputFiles, stage_inputs

logger = logging.getLogger(__name__)
_LABEL = "ai.harnyx.artifact-storage"
_MODULE = "harnyx_validator.infrastructure.artifact_storage_helper"
_PYTHON = "/workspace/.venv/bin/python"
_EXHAUSTED_RECLAIM_BUDGET_SECONDS = 15.0


class _State(BaseModel):
    running: bool = Field(alias="Running")
    started_at: str = Field(alias="StartedAt")


class _Config(BaseModel):
    labels: dict[str, str] | None = Field(default=None, alias="Labels")


class _Container(BaseModel):
    identifier: str = Field(alias="Id")
    image: str = Field(default="", alias="Image")
    state: _State = Field(alias="State")
    config: _Config = Field(alias="Config")


class _Volume(BaseModel):
    name: str = Field(alias="Name")
    mountpoint: str = Field(alias="Mountpoint")
    labels: dict[str, str] | None = Field(default=None, alias="Labels")
    options: dict[str, str] | None = Field(default=None, alias="Options")


class ValidatorRuntimeIdentity(BaseModel):
    """Strict Docker identity used to fence recovery across container restarts."""

    model_config = ConfigDict(frozen=True)
    container_id: str = Field(min_length=1)
    started_at: str = Field(min_length=1)
    image_id: str = Field(min_length=1)


class DockerServerVersion(BaseModel):
    engine: str = Field(alias="Version", min_length=1, max_length=128)
    api: str = Field(alias="ApiVersion", min_length=1, max_length=128)


def read_docker_server_version() -> DockerServerVersion:
    result = subprocess.run(
        ["docker", "version", "--format", "{{json .Server}}"],  # noqa: S607
        capture_output=True, text=True, check=True, timeout=10,
    )
    return DockerServerVersion.model_validate_json(result.stdout)


class DockerCgroupInfo(BaseModel):
    version: str | None = Field(default=None, alias="CgroupVersion", max_length=32)
    driver: str | None = Field(default=None, alias="CgroupDriver", max_length=64)

    @field_validator("version", "driver", mode="before")
    @classmethod
    def _blank_to_none(cls, value: object) -> object:
        del cls
        if value is None or not isinstance(value, str):
            return value
        normalized = value.strip()
        return normalized or None


def read_docker_cgroup_info() -> DockerCgroupInfo:
    result = subprocess.run(
        ["docker", "info", "--format", "{{json .}}"],  # noqa: S607
        capture_output=True, text=True, check=True, timeout=10,
    )
    return DockerCgroupInfo.model_validate_json(result.stdout)


class ArtifactStorageSandboxManager:
    def __init__(
        self,
        docker_manager: DockerSandboxManager,
        identity: ValidatorRuntimeIdentity,
        *,
        iops: int,
        bytes_per_second: int,
        docker_binary: str = "docker",
        pool_name: str = "harnyx-artifact-storage",
        image_bytes: int = IMAGE_BYTES,
        state_dir: Path | None = None,
        should_use_cgroup_isolation: Callable[[], bool] | None = None,
        on_cgroup_isolation_fallback: Callable[[CgroupIsolationSetupError], None] | None = None,
    ) -> None:
        if iops <= 0 or bytes_per_second <= 0:
            raise ValueError("artifact I/O limits must be positive")
        self._state_dir = state_dir
        self._should_use_cgroup_isolation = should_use_cgroup_isolation
        self._on_cgroup_isolation_fallback = on_cgroup_isolation_fallback
        self._verified_inputs = VerifiedInputFiles()
        self._workspace_inputs: dict[tuple[str, str], Path] = {}
        self._input_roots: dict[str, tuple[Path, str]] = {}
        self._iops = iops
        self._bytes_per_second = bytes_per_second
        self._docker_manager = docker_manager
        self._identity = identity
        self._docker = docker_binary
        self._pool = pool_name
        self._helper = f"{pool_name}-helper"
        self._backing = f"{pool_name}-backing"
        self._image_bytes = image_bytes
        self._mountpoint = ""
        self._lifecycle_lock = threading.Lock()
        self._preparations = threading.Condition()
        self._preparing: dict[str, int] = {}
        self._stopping = 0
        self._ready = False
        self._helper_started = False
        self._claimed = False
        self._uncertain_creation = False
        self._uncertain_stop = False
        self.stage = "initialization"
        self._deployments: dict[str, str] = {}
        self._gate_deployments: dict[str, str] = {}
        self._uncertain_containers: set[str] = set()
        self._uncertain_gate_volumes: set[str] = set()
        self._reclaim_sweep_cursor = 0

    def _run(self, *args: str, data: str | None = None, timeout: float | None = None) -> str:
        self.stage = "docker " + " ".join(args[:2])
        effective_timeout = 145.0 if timeout is None else max(0.1, timeout)
        try:
            result = subprocess.run(  # noqa: S603
                [self._docker, *args],
                input=data,
                capture_output=True,
                text=True,
                check=True,
                timeout=effective_timeout,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"artifact storage {args[:2]} exit {exc.returncode}: {exc.stderr[-4000:]}") from exc
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr or b""
            message = stderr.decode(errors="replace") if isinstance(stderr, bytes) else stderr
            raise RuntimeError(f"artifact storage {args[:2]} timed out: {message[-4000:]}") from exc
        return result.stdout.strip()

    def _container(self, name: str, *, timeout: float | None = None) -> _Container | None:
        if timeout is None:
            ids = self._run("container", "ls", "-aq", "--no-trunc", "--filter", f"name=^/{name}$")
            if not ids:
                return None
            containers = TypeAdapter(list[_Container]).validate_json(self._run("inspect", name))
            return containers[0]
        deadline = time.monotonic() + timeout
        ids = self._run("container", "ls", "-aq", "--no-trunc", "--filter", f"name=^/{name}$", timeout=timeout)
        if not ids:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"container inspect budget exhausted for {name}")
        containers = TypeAdapter(list[_Container]).validate_json(self._run("inspect", name, timeout=remaining))
        return containers[0]

    def _volume(self, name: str, *, timeout: float | None = None) -> _Volume | None:
        if timeout is None:
            names = self._run("volume", "ls", "--format", "{{.Name}}", "--filter", f"name=^{name}$")
            if name not in names.splitlines():
                return None
            return TypeAdapter(list[_Volume]).validate_json(self._run("volume", "inspect", name))[0]
        deadline = time.monotonic() + timeout
        names = self._run("volume", "ls", "--format", "{{.Name}}", "--filter", f"name=^{name}$", timeout=timeout)
        if name not in names.splitlines():
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"volume inspect budget exhausted for {name}")
        return TypeAdapter(list[_Volume]).validate_json(self._run("volume", "inspect", name, timeout=remaining))[0]

    def _owned(self, labels: dict[str, str] | None) -> None:
        if labels is None or labels.get(_LABEL) != self._pool:
            raise RuntimeError("artifact storage resource ownership uncertain; retained")

    def _request(self, request: Request, *, timeout: float | None = None) -> Reply:
        try:
            if timeout is None:
                raw = self._run(
                    "exec", "-i", self._helper, _PYTHON, "-m", _MODULE,
                    data=request.model_dump_json() + "\n",
                )
            else:
                raw = self._run(
                    "exec", "-i", self._helper, _PYTHON, "-m", _MODULE,
                    data=request.model_dump_json() + "\n",
                    timeout=timeout,
                )
        finally:
            self.stage = f"helper {request.action}"
        reply = Reply.model_validate_json(raw)
        if reply.error is not None:
            message = f"artifact storage {request.action}: {reply.error}\n{reply.error_trace or ''}"
            if reply.error_code == "exhausted":
                raise ArtifactStorageExhaustedError(message)
            raise RuntimeError(message)
        return reply

    def recover(self, *, sandbox_labels: dict[str, str], sandbox_name_prefix: str) -> None:
        """Claim ownership before stale sandbox removal; never recover a live owner."""
        with self._lifecycle_lock, self._preparations:
            self._ready = False
            previous = self._container(self._helper)
            previous_image_id: str | None = None
            if previous is not None:
                labels = previous.config.labels or {}
                self._owned(labels)
                self._confirm_owner_ended(RuntimeOwner(
                    container_id=labels[f"{_LABEL}.container"], started_at=labels[f"{_LABEL}.started"],
                ))
                if previous.image and previous.image != self._identity.image_id:
                    previous_image_id = previous.image
                self._run("rm", "-f", previous.identifier)
            backing = self._volume(self._backing)
            if backing is None:
                self._run("volume", "create", "--label", f"{_LABEL}={self._pool}", self._backing)
                backing = self._volume(self._backing)
            if backing is None:
                raise RuntimeError("artifact storage backing volume creation unconfirmed")
            self._owned(backing.labels)
            self._mountpoint = backing.mountpoint
            # Docker atomically reserves the helper name. A concurrent loser must
            # not clean up the winner or any of its sandboxes.
            self._run(
                "run", "-d", "--name", self._helper,
                "--label", f"{_LABEL}={self._pool}",
                "--label", f"{_LABEL}.container={self._identity.container_id}",
                "--label", f"{_LABEL}.started={self._identity.started_at}",
                "--user", "0", "--network", "none", "--read-only",
                "--cap-drop", "ALL", "--cap-add", "MKNOD", "--security-opt", "no-new-privileges",
                "--device", "/dev/loop-control:/dev/loop-control:rw",
                "--device-cgroup-rule", "b 7:* rwm",
                "--mount", f"type=volume,src={self._backing},dst=/backing",
                "--entrypoint", _PYTHON, self._identity.image_id, "-m", _MODULE, "serve", str(self._image_bytes),
            )
            self._helper_started = True
            deadline = time.monotonic() + 15
            while True:
                try:
                    old_owner = self._request(Request(action="owner")).owner
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
            if old_owner is not None:
                self._confirm_owner_ended(old_owner)
            self._request(Request(action="claim", owner=RuntimeOwner(
                container_id=self._identity.container_id, started_at=self._identity.started_at,
            )))
            self._claimed = True
            if not self._docker_manager.cleanup_stale_sandbox_containers(
                labels=sandbox_labels, name_prefix=sandbox_name_prefix,
            ):
                raise RuntimeError("stale sandbox removal unconfirmed; storage recovery blocked")
            if not self._docker_manager.cleanup_stale_gate_volumes(labels=sandbox_labels):
                raise RuntimeError("stale sandbox gate volume removal unconfirmed; storage recovery blocked")
            for slot in self._request(Request(action="list")).slots:
                self._reclaim(slot)
            self._reclaim_sweep_cursor = 0
            # A real prepare/mount/cleanup proves permissions and utilities at
            # recovery, before marking this manager ready. It uses one fixed slot.
            probe = self._prepare(f"{sandbox_name_prefix}storage-probe")
            failed_stage = "probe complete"
            try:
                loop_number = self._loop_number(probe)
                self._run(
                    "create", "--name", probe.consumer,
                    *(arg for key, value in sandbox_labels.items() for arg in ("--label", f"{key}={value}")),
                    "--network", "none", "--read-only",
                    "--cap-drop", "ALL", "--user", "1000:1000", "--security-opt", "no-new-privileges",
                    "--mount", f"type=volume,src={self._filesystem(probe)},dst=/probe,volume-nocopy",
                    "--entrypoint", _PYTHON, self._identity.image_id, "-m", _MODULE, "probe",
                    str(loop_number), str(self._iops), str(self._bytes_per_second),
                )
                limits = self._io_limits(probe)
                self.stage = "create with block I/O"
                self._docker_manager.recreate_with_block_io(probe.consumer, limits)
                self._run("start", "--attach", probe.consumer)
            except SandboxStartError:
                self._uncertain_creation = True
                failed_stage = self.stage
                raise
            except Exception:
                failed_stage = self.stage
                raise
            finally:
                if not self._uncertain_creation:
                    if self._container(probe.consumer) is not None:
                        self._run("rm", "-f", probe.consumer)
                    self._reclaim(probe)
                self.stage = failed_stage
            self._prune_superseded_validator_images(previous_image_id=previous_image_id)
            self._ready = True

    def _prune_superseded_validator_images(self, *, previous_image_id: str | None) -> None:
        extra_candidates = (previous_image_id,) if previous_image_id else ()
        try:
            self._docker_manager.prune_dangling_images(
                current_image=self._identity.image_id,
                extra_candidate_ids=extra_candidates,
            )
        except Exception:
            logger.warning(
                "failed pruning superseded dangling validator images during storage recovery",
                exc_info=True,
            )

    def _confirm_owner_ended(self, owner: RuntimeOwner) -> None:
        ids = self._run("container", "ls", "-aq", "--no-trunc", "--filter", f"id={owner.container_id}")
        if ids:
            inspected = TypeAdapter(list[_Container]).validate_json(self._run("inspect", owner.container_id))[0]
            if inspected.state.running and inspected.state.started_at == owner.started_at:
                raise RuntimeError("artifact storage already belongs to a live validator incarnation")

    def _filesystem(self, slot: Slot) -> str:
        return f"{self._pool}-slot-{slot.index}"

    def _active_consumers(self) -> set[str]:
        with self._preparations:
            return (
                set(self._deployments.values())
                | set(self._gate_deployments.values())
                | set(self._preparing)
            )

    def _reclaim_one_unreferenced_slot(self, *, exclude: set[str]) -> bool:
        """Reclaim at most one unreferenced slot under a rotating, bounded sweep budget."""
        with self._preparations:
            if self._uncertain_stop:
                return False
        deadline = time.monotonic() + _EXHAUSTED_RECLAIM_BUDGET_SECONDS
        list_timeout = deadline - time.monotonic()
        if list_timeout <= 0:
            return False
        try:
            slots = self._request(Request(action="list"), timeout=list_timeout).slots
        except Exception:
            logger.warning(
                "failed listing slots while attempting exhausted-pool reclamation",
                exc_info=True,
            )
            return False
        active = self._active_consumers() | exclude
        ordered = sorted(slots, key=lambda slot: (slot.index - self._reclaim_sweep_cursor) % SLOT_COUNT)
        for slot in ordered:
            if slot.consumer in active:
                continue
            if time.monotonic() >= deadline:
                break
            self._reclaim_sweep_cursor = (slot.index + 1) % SLOT_COUNT
            try:
                self._reclaim(slot, deadline=deadline)
                return True
            except Exception:
                logger.warning(
                    "unreferenced artifact storage slot reclamation failed; allocation retained",
                    extra={"consumer": slot.consumer, "slot_index": slot.index},
                    exc_info=True,
                )
        return False

    def _prepare(self, consumer: str) -> Slot:
        try:
            slot = self._request(Request(action="prepare", consumer=consumer)).slots[0]
        except ArtifactStorageExhaustedError:
            if not self._reclaim_one_unreferenced_slot(exclude={consumer}):
                raise
            slot = self._request(Request(action="prepare", consumer=consumer)).slots[0]
        name = self._filesystem(slot)
        if self._volume(name) is not None:
            raise RuntimeError(f"unexpected existing filesystem volume {name}; allocation retained")
        device = str(PurePosixPath(self._mountpoint) / f"slot-{slot.index}.node")
        self._run(
            "volume", "create", "--label", f"{_LABEL}={self._pool}",
            "--label", f"{_LABEL}.consumer={consumer}", "--driver", "local",
            "--opt", "type=ext4", "--opt", f"device={device}",
            "--opt", "o=rw,nosuid,nodev,noexec", name,
        )
        return slot

    def _loop_number(self, slot: Slot) -> int:
        number = self._request(Request(action="device", index=slot.index)).loop_number
        if number is None:
            raise RuntimeError("artifact loop device identity unavailable")
        return number

    def _io_limits(self, slot: Slot) -> BlockIOLimits:
        # Use the exact owned node already used by the filesystem volume.
        return BlockIOLimits(
            device=str(PurePosixPath(self._mountpoint) / f"slot-{slot.index}.node"),
            iops=self._iops, bytes_per_second=self._bytes_per_second,
        )

    @staticmethod
    def _remaining_budget(deadline: float | None, *, slot_index: int) -> float | None:
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"slot {slot_index}: reclaim budget exhausted; retained")
        return remaining

    def _reclaim(self, slot: Slot, *, deadline: float | None = None) -> None:
        remaining = self._remaining_budget(deadline, slot_index=slot.index)
        existing_container = (
            self._container(slot.consumer)
            if remaining is None
            else self._container(slot.consumer, timeout=remaining)
        )
        if existing_container is not None:
            raise RuntimeError(f"slot {slot.index}: consumer remains; storage retained")
        name = self._filesystem(slot)
        remaining = self._remaining_budget(deadline, slot_index=slot.index)
        volume = self._volume(name) if remaining is None else self._volume(name, timeout=remaining)
        if volume is not None:
            self._owned(volume.labels)
            expected = str(PurePosixPath(self._mountpoint) / f"slot-{slot.index}.node")
            if (
                (volume.labels or {}).get(f"{_LABEL}.consumer") != slot.consumer
                or (volume.options or {}).get("device") != expected
            ):
                raise RuntimeError(f"slot {slot.index}: filesystem identity uncertain; retained")
            remaining = self._remaining_budget(deadline, slot_index=slot.index)
            if remaining is None:
                self._run("volume", "rm", name)  # no force; Docker refuses remaining references
            else:
                self._run("volume", "rm", name, timeout=remaining)
        remaining = self._remaining_budget(deadline, slot_index=slot.index)
        still_present = self._volume(name) if remaining is None else self._volume(name, timeout=remaining)
        if still_present is not None:
            raise RuntimeError(f"slot {slot.index}: volume removal unconfirmed")
        with self._preparations:
            self._input_roots.pop(slot.consumer, None)
        if self._state_dir is not None and Path(slot.consumer).name == slot.consumer:
            directory = self._state_dir / "competition-inputs" / slot.consumer
            if directory.exists():
                for workspace in directory.iterdir():
                    self._verified_inputs.forget(workspace)
                shutil.rmtree(directory)
        remaining = self._remaining_budget(deadline, slot_index=slot.index)
        if remaining is None:
            self._request(Request(action="reclaim", index=slot.index))
        else:
            self._request(
                Request(action="reclaim", index=slot.index, timeout_seconds=min(120.0, remaining)),
                timeout=remaining,
            )

    def start(self, options: SandboxOptions) -> SandboxDeployment:
        # Keep launch and activation inside the lifecycle lock: otherwise close
        # could delete the volume before Docker uses it (Docker would recreate
        # an unlimited ordinary named volume).
        with self._lifecycle_lock:
            with self._preparations:
                if not self._ready:
                    raise RuntimeError("artifact storage not ready")
            try:
                slot = self._prepare(options.container_name)
            except Exception:
                self._cleanup_consumer(options.container_name)
                raise
            try:
                self._loop_number(slot)
                if self._state_dir is not None:
                    root = self._state_dir / "competition-inputs" / options.container_name
                    root.mkdir(parents=True, exist_ok=False)
                    mount = resolve_artifact_state_mount(
                        state_dir=self._state_dir, artifact_host_path=root / "input",
                        artifact_container_path="/sandbox/problem-inputs/input",
                    )
                    options = replace(options, volumes=(*options.volumes, *mount.bind_volumes),
                                      volume_subpath_mounts=(*options.volume_subpath_mounts, *mount.volume_subpaths))
                    with self._preparations:
                        self._input_roots[options.container_name] = (root, self._filesystem(slot))
                effective_limits = options.query_memory_limits_mib
                if (
                    effective_limits is not None
                    and self._should_use_cgroup_isolation is not None
                    and not self._should_use_cgroup_isolation()
                ):
                    effective_limits = None
                launch_options = replace(
                    options,
                    volumes=(*options.volumes, (self._filesystem(slot), "/sandbox/queries", "rw")),
                    block_io_limits=self._io_limits(slot),
                    query_memory_limits_mib=effective_limits,
                )
                try:
                    deployment = self._docker_manager.start(launch_options)
                except CgroupIsolationSetupError as exc:
                    if launch_options.query_memory_limits_mib is None or self._on_cgroup_isolation_fallback is None:
                        raise
                    logger.warning(
                        "sandbox cgroup isolation setup failed; retrying in flat-cgroup fallback mode",
                        extra={"data": {"stage": exc.stage, "error": str(exc)}},
                    )
                    try:
                        self._on_cgroup_isolation_fallback(exc)
                    except Exception:
                        logger.warning(
                            "cgroup isolation fallback callback failed; continuing flat-cgroup retry",
                            exc_info=True,
                        )
                    deployment = self._docker_manager.start(
                        replace(launch_options, query_memory_limits_mib=None),
                    )
            except SandboxStartError as exc:
                unremoved = exc.unremoved_deployment
                is_gate_only = not unremoved.identifier and bool(unremoved.gate_volume)
                if not is_gate_only:
                    self._uncertain_creation = True
                with self._preparations:
                    if unremoved.identifier:
                        self._deployments[unremoved.identifier] = options.container_name
                    if unremoved.gate_volume:
                        self._gate_deployments[unremoved.gate_volume] = options.container_name
                        if is_gate_only:
                            self._uncertain_gate_volumes.add(unremoved.gate_volume)
                raise
            except Exception:
                self._cleanup_consumer(options.container_name)
                raise
            if deployment.identifier or deployment.gate_volume:
                with self._preparations:
                    if deployment.identifier:
                        self._deployments[deployment.identifier] = options.container_name
                    if deployment.gate_volume:
                        self._gate_deployments[deployment.gate_volume] = options.container_name
            try:
                self._request(Request(action="activate", index=slot.index))
            except Exception as exc:
                raise SandboxStartError(
                    "artifact storage activation unconfirmed", unremoved_deployment=deployment,
                ) from exc
            return deployment

    def prepare_inputs(
        self, identifier: str, files: tuple[CompetitionInputDownload, ...], stopped: threading.Event | None = None,
    ) -> str:
        with self._preparations:
            if not self._ready:
                raise RuntimeError("artifact storage not ready")
            consumer = self._deployments[identifier]
            root, volume = self._input_roots[consumer]
            self._preparing[consumer] = self._preparing.get(consumer, 0) + 1
        directory = None
        try:
            directory = stage_inputs(root, files, stopped or threading.Event(), self._verified_inputs)
            key = uuid4().hex
            if stopped and stopped.is_set():
                raise InterruptedError("competition input preparation cancelled")
            self._run(
                "run", "--rm", "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--user", "0", "--security-opt", "no-new-privileges",
                "--mount", f"type=volume,src={volume},dst=/queries,volume-nocopy",
                "--entrypoint", _PYTHON, self._identity.image_id, "-m", _MODULE, "workspace", key, directory.name,
            )
            with self._preparations:
                if self._deployments.get(identifier) != consumer:
                    raise RuntimeError("competition sandbox stopped during input preparation")
                self._workspace_inputs[identifier, key] = directory
            return key
        except BaseException:
            if directory is not None:
                self._verified_inputs.forget(directory)
                shutil.rmtree(directory)
            raise
        finally:
            with self._preparations:
                self._preparing[consumer] -= 1
                if not self._preparing[consumer]:
                    del self._preparing[consumer]
                    self._preparations.notify_all()

    def release_inputs(self, identifier: str, workspace: str) -> None:
        with self._preparations:
            directory = self._workspace_inputs.get((identifier, workspace))
            if directory is None:
                return
            self._verified_inputs.forget(directory)
            if directory.exists():
                shutil.rmtree(directory)
            del self._workspace_inputs[identifier, workspace]

    def _cleanup_consumer(self, consumer: str) -> None:
        try:
            for slot in self._request(Request(action="list")).slots:
                if slot.consumer == consumer:
                    self._reclaim(slot)
        except Exception:
            logger.exception("artifact storage cleanup failed; allocation retained", extra={"consumer": consumer})

    def _record_uncertain_stop(self, deployment: SandboxDeployment) -> None:
        recorded = False
        if deployment.identifier:
            self._uncertain_containers.add(deployment.identifier)
            recorded = True
        if deployment.gate_volume:
            self._uncertain_gate_volumes.add(deployment.gate_volume)
            recorded = True
        if not recorded:
            self._uncertain_stop = True

    def _clear_uncertain_stop(self, deployment: SandboxDeployment) -> None:
        if deployment.identifier:
            self._uncertain_containers.discard(deployment.identifier)
        if deployment.gate_volume:
            self._uncertain_gate_volumes.discard(deployment.gate_volume)

    def _confirm_mapped_gate_volumes_absent(self) -> None:
        remaining_gate_volumes: list[str] = []
        for gate_volume in sorted(self._gate_deployments):
            if not gate_volume:
                continue
            try:
                existing = self._volume(gate_volume)
            except Exception as exc:
                logger.warning(
                    "retaining artifact storage for recovery because mapped gate volume absence is unconfirmed",
                    extra={"data": {"gate_volume": gate_volume}},
                    exc_info=True,
                )
                raise RuntimeError(
                    f"gate volume {gate_volume} removal unconfirmed; storage retained for recovery"
                ) from exc
            if existing is not None:
                remaining_gate_volumes.append(gate_volume)
        if remaining_gate_volumes:
            logger.warning(
                "retaining artifact storage for recovery because mapped gate volumes remain",
                extra={"data": {"gate_volumes": remaining_gate_volumes}},
            )
            raise RuntimeError(
                f"gate volumes remain ({', '.join(remaining_gate_volumes)}); storage retained for recovery"
            )

    def stop(self, deployment: SandboxDeployment) -> bool:
        with self._preparations:
            self._stopping += 1
        removed = False
        try:
            removed = self._docker_manager.stop(deployment)
        finally:
            with self._preparations:
                if removed:
                    self._clear_uncertain_stop(deployment)
                else:
                    self._record_uncertain_stop(deployment)
                self._stopping -= 1
                if not self._stopping:
                    self._preparations.notify_all()
        if not removed:
            logger.warning(
                "sandbox removal unconfirmed; retaining storage uncertainty for recovery",
                extra={
                    "data": {
                        "container": deployment.identifier or None,
                        "gate_volume": deployment.gate_volume or None,
                    }
                },
            )
            return False
        if deployment.identifier or deployment.gate_volume:
            with self._lifecycle_lock, self._preparations:
                consumer: str | None = None
                if deployment.identifier:
                    consumer = self._deployments.pop(deployment.identifier, None)
                if deployment.gate_volume:
                    gate_consumer = self._gate_deployments.pop(deployment.gate_volume, None)
                    if consumer is None:
                        consumer = gate_consumer
                if consumer is None:
                    consumer = deployment.identifier
                if consumer:
                    self._preparations.wait_for(lambda: consumer not in self._preparing)
                    if deployment.identifier:
                        for lease in tuple(self._workspace_inputs):
                            if lease[0] == deployment.identifier:
                                del self._workspace_inputs[lease]
                    self._cleanup_consumer(consumer)
        return True

    def finish_probe(self) -> None:
        """Clean only a helper acquired by this manager; retain uncertain resources."""
        if not self._helper_started:
            raise RuntimeError("probe helper acquisition unconfirmed; resources retained for recovery")
        if self._claimed:
            self.close()
        else:
            self._run("rm", "-f", self._helper)
            raise RuntimeError("probe ownership claim incomplete; backing resources retained for recovery")

    def close(self) -> None:
        """Release helper only after all slots have been reclaimed."""
        with self._preparations:
            self._ready = False
            self._preparations.notify_all()
        # Close admission before waiting for an in-flight launch. Never wait for
        # the lifecycle lock while holding the condition needed by that launch.
        with self._lifecycle_lock, self._preparations:
            self._preparations.wait_for(lambda: not self._preparing and not self._stopping)
            if (
                self._uncertain_creation
                or self._uncertain_stop
                or self._uncertain_containers
                or self._uncertain_gate_volumes
            ):
                logger.warning(
                    "retaining artifact storage for recovery due to uncertain sandbox lifecycle state",
                    extra={
                        "data": {
                            "uncertain_creation": self._uncertain_creation,
                            "uncertain_stop": self._uncertain_stop,
                            "uncertain_containers": sorted(self._uncertain_containers),
                            "uncertain_gate_volumes": sorted(self._uncertain_gate_volumes),
                        }
                    },
                )
                raise RuntimeError("container creation outcome uncertain; storage retained for recovery")
            self._confirm_mapped_gate_volumes_absent()
            for slot in self._request(Request(action="list")).slots:
                self._reclaim(slot)
            self._request(Request(action="release"))
            self._run("rm", "-f", self._helper)
