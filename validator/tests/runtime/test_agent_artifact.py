from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from harnyx_commons.sandbox.agent_staging import MAX_AGENT_BYTES
from harnyx_validator.application.dto.evaluation import ScriptArtifactSpec
from harnyx_validator.infrastructure.tools.platform_client import PlatformClientError
from harnyx_validator.runtime import agent_artifact as agent_artifact_mod
from harnyx_validator.runtime.agent_artifact import (
    ArtifactPreparationError,
    prune_stale_platform_agents,
    resolve_platform_agent_spec,
)


class _FlakyPlatformClient:
    def __init__(
        self,
        *,
        failures_before_success: int,
        data: bytes,
        error_factory: type[Exception] | None = None,
    ) -> None:
        self.failures_before_success = failures_before_success
        self.data = data
        self.error_factory = error_factory
        self.calls = 0

    def fetch_artifact(self, _batch_id: UUID, _artifact_id: UUID) -> bytes:
        self.calls += 1
        if self.calls <= self.failures_before_success:
            if self.error_factory is not None:
                raise self.error_factory("transient fetch failure")
            raise PlatformClientError(status_code=500, message="platform returned 500 for GET /artifact")
        return self.data


class _StaticPlatformClient:
    def __init__(self, *, data: bytes) -> None:
        self.data = data
        self.calls = 0

    def fetch_artifact(self, _batch_id: UUID, _artifact_id: UUID) -> bytes:
        self.calls += 1
        return self.data


def _artifact(*, content_hash: str, size_bytes: int) -> ScriptArtifactSpec:
    return ScriptArtifactSpec(
        uid=7,
        artifact_id=uuid4(),
        content_hash=content_hash,
        size_bytes=size_bytes,
    )


def test_resolve_platform_agent_spec_retries_transient_fetch_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"print('ok')\n"
    content_hash = hashlib.sha256(data).hexdigest()
    artifact = _artifact(content_hash=content_hash, size_bytes=len(data))
    client = _FlakyPlatformClient(failures_before_success=2, data=data)
    batch_id = uuid4()
    sleeps: list[float] = []
    monkeypatch.setattr(agent_artifact_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    resolved = resolve_platform_agent_spec(
        batch_id=batch_id,
        artifact=artifact,
        platform_client=client,
        state_dir=tmp_path,
        container_root="/sandbox/state",
    )

    assert client.calls == 3
    assert sleeps == [1.0, 3.0]
    assert resolved.content_hash == content_hash
    assert resolved.host_path.exists()


def test_resolve_platform_agent_spec_retries_read_timeout_with_expected_backoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"print('recovered')\n"
    content_hash = hashlib.sha256(data).hexdigest()
    artifact = _artifact(content_hash=content_hash, size_bytes=len(data))
    client = _FlakyPlatformClient(
        failures_before_success=3,
        data=data,
        error_factory=httpx.ReadTimeout,
    )
    batch_id = uuid4()
    sleeps: list[float] = []
    monkeypatch.setattr(agent_artifact_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    resolved = resolve_platform_agent_spec(
        batch_id=batch_id,
        artifact=artifact,
        platform_client=client,
        state_dir=tmp_path,
        container_root="/sandbox/state",
    )

    assert client.calls == 4
    assert sleeps == [1.0, 3.0, 7.0]
    assert resolved.content_hash == content_hash
    assert resolved.host_path.exists()


def test_resolve_platform_agent_spec_raises_after_read_timeout_retries_exhausted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"print('never')\n"
    content_hash = hashlib.sha256(data).hexdigest()
    artifact = _artifact(content_hash=content_hash, size_bytes=len(data))
    client = _FlakyPlatformClient(
        failures_before_success=4,
        data=data,
        error_factory=httpx.ReadTimeout,
    )
    batch_id = uuid4()
    sleeps: list[float] = []
    monkeypatch.setattr(agent_artifact_mod.time, "sleep", lambda seconds: sleeps.append(seconds))

    with pytest.raises(ArtifactPreparationError, match="transient fetch failure") as exc_info:
        resolve_platform_agent_spec(
            batch_id=batch_id,
            artifact=artifact,
            platform_client=client,
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )

    assert exc_info.value.error_code == "artifact_fetch_failed"
    assert exc_info.value.exception_type == "ReadTimeout"
    assert client.calls == 4
    assert sleeps == [1.0, 3.0, 7.0]


def test_resolve_platform_agent_spec_does_not_retry_hash_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = b"print('bad-hash')\n"
    artifact = _artifact(content_hash="expected-hash", size_bytes=len(data))
    client = _StaticPlatformClient(data=data)
    batch_id = uuid4()

    def _unexpected_sleep(_seconds: float) -> None:
        raise AssertionError("deterministic artifact failures must not sleep/retry")

    monkeypatch.setattr(agent_artifact_mod.time, "sleep", _unexpected_sleep)

    with pytest.raises(ArtifactPreparationError, match="sha256 mismatch") as exc_info:
        resolve_platform_agent_spec(
            batch_id=batch_id,
            artifact=artifact,
            platform_client=client,
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )

    assert exc_info.value.error_code == "artifact_hash_mismatch"
    assert client.calls == 1


def test_resolve_platform_agent_spec_maps_oversized_source_to_script_validation_failed(
    tmp_path: Path,
) -> None:
    data = b"x" * (MAX_AGENT_BYTES + 1)
    artifact = _artifact(content_hash=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    client = _StaticPlatformClient(data=data)

    with pytest.raises(ArtifactPreparationError, match="exceeds size limit") as exc_info:
        resolve_platform_agent_spec(
            batch_id=uuid4(),
            artifact=artifact,
            platform_client=client,
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )

    assert exc_info.value.error_code == "script_validation_failed"


def test_resolve_platform_agent_spec_maps_syntax_error_to_script_validation_failed(
    tmp_path: Path,
) -> None:
    data = b"def broken(:\n"
    artifact = _artifact(content_hash=hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    client = _StaticPlatformClient(data=data)

    with pytest.raises(ArtifactPreparationError, match="failed bytecode compilation") as exc_info:
        resolve_platform_agent_spec(
            batch_id=uuid4(),
            artifact=artifact,
            platform_client=client,
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )

    assert exc_info.value.error_code == "script_validation_failed"


def test_prune_stale_platform_agents_protects_active_recent_and_refreshed_entries(
    tmp_path: Path,
) -> None:
    stale_data = b"print('stale')\n"
    active_data = b"print('active')\n"
    reused_data = b"print('reused')\n"
    recent_data = b"print('recent')\n"

    def stage(data: bytes) -> str:
        content_hash = hashlib.sha256(data).hexdigest()
        resolve_platform_agent_spec(
            batch_id=uuid4(),
            artifact=_artifact(content_hash=content_hash, size_bytes=len(data)),
            platform_client=_StaticPlatformClient(data=data),
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )
        return content_hash

    stale_hash = stage(stale_data)
    active_hash = stage(active_data)
    reused_hash = stage(reused_data)
    recent_hash = stage(recent_data)

    old_timestamp = (datetime.now(UTC) - timedelta(hours=48)).timestamp()
    for content_hash in (stale_hash, active_hash, reused_hash):
        agent_dir = tmp_path / "platform_agents" / content_hash
        for entry in agent_dir.iterdir():
            os.utime(entry, (old_timestamp, old_timestamp))
        os.utime(agent_dir, (old_timestamp, old_timestamp))

    # Re-resolving a previously stale staged artifact refreshes its mtime so it survives pruning.
    stage(reused_data)

    cutoff = datetime.now(UTC) - timedelta(hours=24)
    removed = prune_stale_platform_agents(
        state_dir=tmp_path,
        cutoff=cutoff,
        active_content_hashes=frozenset({active_hash}),
    )

    assert removed == (stale_hash,)
    assert not (tmp_path / "platform_agents" / stale_hash).exists()
    assert (tmp_path / "platform_agents" / active_hash / "agent.py").exists()
    assert (tmp_path / "platform_agents" / reused_hash / "agent.py").exists()
    assert (tmp_path / "platform_agents" / recent_hash / "agent.py").exists()


def test_prune_stale_platform_agents_synchronizes_with_concurrent_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading

    data = b"print('race')\n"
    content_hash = hashlib.sha256(data).hexdigest()
    artifact = _artifact(content_hash=content_hash, size_bytes=len(data))
    resolve_platform_agent_spec(
        batch_id=uuid4(),
        artifact=artifact,
        platform_client=_StaticPlatformClient(data=data),
        state_dir=tmp_path,
        container_root="/sandbox/state",
    )

    agent_dir = tmp_path / "platform_agents" / content_hash
    old_timestamp = (datetime.now(UTC) - timedelta(hours=48)).timestamp()
    for entry in agent_dir.iterdir():
        os.utime(entry, (old_timestamp, old_timestamp))
    os.utime(agent_dir, (old_timestamp, old_timestamp))

    prune_inspected = threading.Event()
    allow_prune_delete = threading.Event()
    original_latest_mtime = agent_artifact_mod._latest_mtime

    def slow_latest_mtime(path: Path) -> datetime:
        result = original_latest_mtime(path)
        prune_inspected.set()
        assert allow_prune_delete.wait(timeout=5)
        return result

    monkeypatch.setattr(agent_artifact_mod, "_latest_mtime", slow_latest_mtime)

    prune_result: list[tuple[str, ...]] = []

    def run_prune() -> None:
        prune_result.append(
            prune_stale_platform_agents(
                state_dir=tmp_path,
                cutoff=datetime.now(UTC) - timedelta(hours=24),
                active_content_hashes=frozenset(),
            )
        )

    prune_thread = threading.Thread(target=run_prune)
    prune_thread.start()
    assert prune_inspected.wait(timeout=5)

    stage_result: list[Path] = []
    stage_done = threading.Event()

    def run_stage() -> None:
        resolved = resolve_platform_agent_spec(
            batch_id=uuid4(),
            artifact=artifact,
            platform_client=_StaticPlatformClient(data=data),
            state_dir=tmp_path,
            container_root="/sandbox/state",
        )
        stage_result.append(resolved.host_path)
        stage_done.set()

    stage_thread = threading.Thread(target=run_stage)
    stage_thread.start()
    # Staging must wait for the in-progress prune check+delete rather than reusing a dir about to be deleted.
    assert not stage_done.wait(timeout=0.1)

    allow_prune_delete.set()
    prune_thread.join(timeout=5)
    stage_thread.join(timeout=5)
    assert not prune_thread.is_alive()
    assert not stage_thread.is_alive()

    assert prune_result == [(content_hash,)]
    assert len(stage_result) == 1
    assert stage_result[0].exists()
    assert stage_result[0].read_bytes() == data


