"""Protect bounded accounting and destructive recovery ownership."""
from __future__ import annotations

import os
import struct
from pathlib import Path
from unittest.mock import Mock

import pytest

from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxStartError
from harnyx_commons.sandbox.options import SandboxOptions
from harnyx_validator.infrastructure.artifact_storage import (
    ArtifactStorageSandboxManager,
    ValidatorRuntimeIdentity,
    _Config,
    _Container,
    _State,
)
from harnyx_validator.infrastructure.artifact_storage_helper import DiskPool, Reply, Request, Slot


def test_all_slots_including_failed_preparations_count_toward_bound(tmp_path):
    pool = DiskPool(tmp_path, 4096)
    for index in range(15):
        pool._save(Slot(index=index, consumer=f"consumer-{index}"))
    with pytest.raises(RuntimeError, match="all 15 slots"):
        pool.prepare("sixteenth")
    assert len(pool.slots()) == 15
    assert not list(tmp_path.glob("*.img"))


@pytest.mark.parametrize("suffix", ["img", "node", "pending"])
def test_orphan_files_are_not_treated_as_available_slots(tmp_path, suffix):
    pool = DiskPool(tmp_path)
    (tmp_path / f"slot-0.{suffix}").touch()
    with pytest.raises(RuntimeError, match="unrecognized resources"):
        pool.prepare("new")


def test_preallocation_failure_keeps_owned_image_and_slot(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path, 4096)

    def full(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "posix_fallocate", full, raising=False)
    with pytest.raises(OSError, match="disk full"):
        pool.prepare("consumer")
    slot = pool.slots()[0]
    assert slot.phase == "reserved"
    assert (slot.device, slot.inode) == ((tmp_path / "slot-0.img").stat().st_dev,
                                       (tmp_path / "slot-0.img").stat().st_ino)


def test_reclaim_refuses_replaced_backing_identity(tmp_path):
    pool = DiskPool(tmp_path)
    image = tmp_path / "slot-0.img"
    image.touch()
    slot = Slot(index=0, consumer="consumer", device=image.stat().st_dev, inode=image.stat().st_ino + 1)
    pool._save(slot)
    with pytest.raises(RuntimeError, match="backing identity uncertain"):
        pool.reclaim(slot)
    assert image.exists()
    assert pool.slots()[0].phase == "reclaiming"


def test_activation_does_not_arm_automatic_detachment_on_another_backing(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer", device=1, inode=2, phase="attached")
    pool._save(slot)
    (tmp_path / "slot-0.node").touch()
    status = bytearray(232)
    struct.pack_into("=QQ", status, 0, 1, 3)
    ioctl = Mock(return_value=bytes(status))
    monkeypatch.setattr("harnyx_validator.infrastructure.artifact_storage_helper.fcntl.ioctl", ioctl)

    with pytest.raises(RuntimeError, match="mapping changed"):
        pool.activate(slot)

    assert pool.slots()[0].phase == "attached"
    assert [call.args[1] for call in ioctl.call_args_list] == [0x4C05]  # Read status only; never mutate the peer.


def test_partial_reclaim_can_finish_without_reallocating_image(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer", device=1, inode=2, phase="reclaiming")
    pool._save(slot)
    monkeypatch.setattr(pool, "_matching_loops", lambda _: [])
    pool.reclaim(slot)
    assert pool.slots() == []


@pytest.mark.parametrize("failure", ["autoclear", "identity"])
def test_activation_preserves_image_when_safe_unlink_is_unconfirmed(tmp_path, monkeypatch, failure):
    pool = DiskPool(tmp_path)
    image = tmp_path / "slot-0.img"
    image.write_bytes(b"retained")
    info = image.stat()
    slot = Slot(index=0, consumer="consumer", device=info.st_dev,
                inode=info.st_ino + (failure == "identity"), phase="attached")
    pool._save(slot)
    (tmp_path / "slot-0.node").touch()
    status = bytearray(232)
    struct.pack_into("=QQ", status, 0, slot.device, slot.inode)
    struct.pack_into("=I", status, 52, 4 if failure == "identity" else 0)
    monkeypatch.setattr("harnyx_validator.infrastructure.artifact_storage_helper.fcntl.ioctl",
                        Mock(return_value=bytes(status)))

    with pytest.raises(RuntimeError, match="backing identity uncertain|automatic loop detachment unconfirmed"):
        pool.activate(slot)

    assert image.read_bytes() == b"retained"
    assert pool.slots()[0].phase == "attached"


def test_missing_image_with_live_mapping_is_retained(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer", device=1, inode=2)
    pool._save(slot)
    monkeypatch.setattr(pool, "_matching_loops", lambda _: [4])
    with pytest.raises(RuntimeError, match="still attached"):
        pool.reclaim(slot)
    assert len(pool.slots()) == 1


def manager():
    return ArtifactStorageSandboxManager(
        Mock(), ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="sha256:image"),
        iops=32, bytes_per_second=4 * 1024**2,
    )


def test_live_incarnation_is_not_reclaimed(monkeypatch):
    storage = manager()
    labels = {"ai.harnyx.artifact-storage": "harnyx-artifact-storage",
              "ai.harnyx.artifact-storage.container": "owner", "ai.harnyx.artifact-storage.started": "now"}
    helper = _Container(Id="helper", State=_State(Running=True, StartedAt="now"), Config=_Config(Labels=labels))
    monkeypatch.setattr(storage, "_container", lambda _: helper)
    commands = []

    def run(*args, **kwargs):
        commands.append(args)
        if args[0] == "inspect":
            return '[{"Id":"owner","State":{"Running":true,"StartedAt":"now"},"Config":{"Labels":{}}}]'
        return "owner"

    monkeypatch.setattr(storage, "_run", run)
    with pytest.raises(RuntimeError, match="live validator incarnation"):
        storage.recover(sandbox_labels={}, sandbox_name_prefix="sandbox-")
    assert not any(cmd[0] == "rm" for cmd in commands)
    storage._docker_manager.cleanup_stale_sandbox_containers.assert_not_called()


def test_storage_cleanup_failure_does_not_override_container_removal(monkeypatch, caplog):
    storage = manager()
    storage._docker_manager.stop.return_value = True
    storage._deployments["container-id"] = "consumer"
    request = Mock(side_effect=RuntimeError("helper died"))
    monkeypatch.setattr(storage, "_request", request)
    assert storage.stop(SandboxDeployment(client=Mock(), identifier="container-id"))
    request.assert_called_once()


def test_unremoved_start_failure_preserves_consumer_for_later_stop(monkeypatch):
    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    slot = Slot(index=0, consumer="consumer")
    monkeypatch.setattr(storage, "_prepare", lambda _: slot)
    monkeypatch.setattr(storage, "_loop_number", lambda _: 7)
    deployment = SandboxDeployment(client=Mock(), identifier="id")
    storage._docker_manager.start.side_effect = SandboxStartError("failed", unremoved_deployment=deployment)
    with pytest.raises(SandboxStartError):
        storage.start(SandboxOptions(image="image", container_name="consumer"))
    assert storage._deployments == {"id": "consumer"}


def test_unconfirmed_container_removal_never_reclaims_storage(monkeypatch):
    storage = manager()
    storage._docker_manager.stop.return_value = False
    reclaim = Mock()
    monkeypatch.setattr(storage, "_cleanup_consumer", reclaim)
    assert not storage.stop(SandboxDeployment(client=Mock(), identifier="id"))
    reclaim.assert_not_called()


def test_shutdown_waits_until_consumer_launch_is_established(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    slot = Slot(index=0, consumer="consumer")
    monkeypatch.setattr(storage, "_prepare", lambda _: slot)
    monkeypatch.setattr(storage, "_loop_number", lambda _: 7)
    entered = threading.Event()
    release = threading.Event()
    launched = threading.Event()
    closing = threading.Event()
    reclaimed = threading.Event()

    def launch(_):
        entered.set()
        assert release.wait(5)
        launched.set()
        return SandboxDeployment(client=Mock(), identifier="id")

    def reclaim(_):
        assert launched.is_set()
        reclaimed.set()
        raise RuntimeError("consumer still exists")

    storage._docker_manager.start.side_effect = launch
    monkeypatch.setattr(storage, "_request", lambda request: Reply(slots=[slot]))
    monkeypatch.setattr(storage, "_reclaim", reclaim)

    def close():
        closing.set()
        storage.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        started = executor.submit(storage.start, SandboxOptions(image="image", container_name="consumer"))
        assert entered.wait(5)
        closed = executor.submit(close)
        assert closing.wait(5)
        assert not reclaimed.wait(0.1)
        release.set()
        assert started.result(timeout=5).identifier == "id"
        with pytest.raises(RuntimeError, match="consumer still exists"):
            closed.result(timeout=5)


def test_disconnected_client_does_not_terminate_helper_request_loop(tmp_path):
    import socket
    import threading

    from harnyx_validator.infrastructure.artifact_storage_helper import _serve_connection

    pool = DiskPool(tmp_path)
    for disconnect in (True, False):
        server, client = socket.socketpair()
        client.sendall(Request(action="owner").model_dump_json().encode() + b"\n")
        if disconnect:
            client.close()
        worker = threading.Thread(target=_serve_connection, args=(pool, server))
        worker.start()
        if not disconnect:
            with client, client.makefile("rb") as stream:
                assert Reply.model_validate_json(stream.readline()).error is None
        worker.join(timeout=5)
        assert not worker.is_alive()


@pytest.mark.parametrize("started_at, running", [("new-start", True), ("now", False)])
def test_ended_incarnation_can_be_recovered(monkeypatch, started_at, running):
    import json

    from harnyx_validator.infrastructure.artifact_storage_helper import RuntimeOwner

    storage = manager()
    inspected = [{"Id": "owner", "State": {"Running": running, "StartedAt": started_at}, "Config": {"Labels": None}}]
    monkeypatch.setattr(storage, "_run", lambda *args: json.dumps(inspected) if args[0] == "inspect" else "owner")
    storage._confirm_owner_ended(RuntimeOwner(container_id="owner", started_at="now"))


def test_owner_record_survives_helper_restart_and_requires_claim(tmp_path):
    from harnyx_validator.infrastructure.artifact_storage_helper import RuntimeOwner

    owner = RuntimeOwner(container_id="owner", started_at="now")
    pool = DiskPool(tmp_path)
    pool.dispatch(Request(action="claim", owner=owner))
    restarted = DiskPool(tmp_path)
    assert restarted.dispatch(Request(action="owner")).owner == owner
    with pytest.raises(RuntimeError, match="has not been claimed"):
        restarted.dispatch(Request(action="prepare", consumer="new"))


def test_interrupted_owner_claim_preserves_incarnation_until_reclaimed(tmp_path):
    from harnyx_validator.infrastructure.artifact_storage_helper import RuntimeOwner

    previous = RuntimeOwner(container_id="old", started_at="before")
    (tmp_path / "runtime.pending").write_text(previous.model_dump_json())
    restarted = DiskPool(tmp_path)
    assert restarted.dispatch(Request(action="owner")).owner == previous
    with pytest.raises(RuntimeError, match="has not been claimed"):
        restarted.dispatch(Request(action="prepare", consumer="new"))
    current = RuntimeOwner(container_id="new", started_at="after")
    restarted.dispatch(Request(action="claim", owner=current))
    assert DiskPool(tmp_path).dispatch(Request(action="owner")).owner == current
    assert not (tmp_path / "runtime.pending").exists()


def test_malformed_pending_owner_is_not_replaced(tmp_path):
    from pydantic import ValidationError

    (tmp_path / "runtime.pending").write_text('{"container_id":')
    with pytest.raises(ValidationError):
        DiskPool(tmp_path).dispatch(Request(action="owner"))
    assert (tmp_path / "runtime.pending").exists()


def test_creation_interrupted_before_identity_save_can_be_reclaimed(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path, 4096)
    save = pool._save

    def interrupted(slot):
        if slot.inode is not None:
            raise RuntimeError("interrupted before identity save")
        save(slot)

    monkeypatch.setattr(pool, "_save", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        pool.prepare("consumer")
    restarted = DiskPool(tmp_path, 4096)
    monkeypatch.setattr(restarted, "_matching_loops", lambda _: [])
    restarted.reclaim(restarted.slots()[0])
    assert restarted.slots() == []
    assert not (tmp_path / "slot-0.img").exists()


@pytest.mark.parametrize("unexpected", ["data", "symlink", "hardlink", "node", "attached"])
def test_missing_identity_does_not_adopt_unexpected_backing(tmp_path, monkeypatch, unexpected):
    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer")
    pool._save(slot)
    image = tmp_path / "slot-0.img"
    image.touch()
    if unexpected == "data":
        image.write_bytes(b"unexpected")
    elif unexpected == "symlink":
        image.unlink()
        (tmp_path / "other").touch()
        image.symlink_to(tmp_path / "other")
    elif unexpected == "hardlink":
        os.link(image, tmp_path / "other")
    elif unexpected == "node":
        (tmp_path / "slot-0.node").touch()
    monkeypatch.setattr(pool, "_matching_loops", lambda _: [1] if unexpected == "attached" else [])
    with pytest.raises(RuntimeError, match="retained"):
        pool.reclaim(slot)
    assert image.exists()
    assert pool.slots()[0] == slot


def test_interrupted_initial_reservation_can_be_recovered(tmp_path, monkeypatch):
    pool = DiskPool(tmp_path, 4096)
    with monkeypatch.context() as patch:
        def interrupted_rename(*args):
            raise OSError("interrupted rename")

        patch.setattr(Path, "replace", interrupted_rename)
        with pytest.raises(OSError, match="interrupted rename"):
            pool.prepare("consumer")
    assert not (tmp_path / "slot-0.img").exists()
    restarted = DiskPool(tmp_path, 4096)
    slots = restarted.slots()
    assert slots == [Slot(index=0, consumer="consumer")]
    restarted.reclaim(slots[0])
    assert restarted.slots() == []
    assert not (tmp_path / "slot-0.pending").exists()


@pytest.mark.parametrize("updates, side_effect", [
    ({"index": 1}, None),
    ({"phase": "active"}, None),
    ({"device": 1, "inode": 2}, None),
    ({}, "img"),
    ({}, "node"),
])
def test_ambiguous_pending_reservation_is_preserved(tmp_path, updates, side_effect):
    slot = Slot(index=0, consumer="consumer").model_copy(update=updates)
    pending = tmp_path / "slot-0.pending"
    pending.write_text(slot.model_dump_json())
    if side_effect:
        (tmp_path / f"slot-0.{side_effect}").touch()
    with pytest.raises(RuntimeError, match="incomplete reservation uncertain"):
        DiskPool(tmp_path).slots()
    assert pending.read_text() == slot.model_dump_json()
    assert not (tmp_path / "slot-0.json").exists()


def test_artifact_start_retains_security_args_and_applies_both_io_limits(monkeypatch):
    storage = manager()
    storage._mountpoint = "/backing"
    storage._iops = 64
    storage._bytes_per_second = 8 * 1024**2
    storage._ready = True
    storage._mountpoint = "/backing"
    slot = Slot(index=0, consumer="consumer")
    monkeypatch.setattr(storage, "_prepare", lambda _: slot)
    monkeypatch.setattr(storage, "_request", lambda _: Reply(loop_number=7))
    storage._docker_manager.start.return_value = SandboxDeployment(client=Mock(), identifier="id")
    storage.start(SandboxOptions(image="image", container_name="consumer", extra_args=("--read-only",)))
    options = storage._docker_manager.start.call_args.args[0]
    assert options.extra_args == ("--read-only",)
    assert options.block_io_limits.device == "/backing/slot-0.node"
    assert options.block_io_limits.iops == 64
    assert options.block_io_limits.bytes_per_second == 8 * 1024**2
    assert options.volumes == (("harnyx-artifact-storage-slot-0", "/sandbox/queries", "rw"),)


def test_missing_loop_identity_cleans_preparation_without_launching(monkeypatch):
    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    monkeypatch.setattr(storage, "_prepare", lambda _: Slot(index=0, consumer="consumer"))
    monkeypatch.setattr(storage, "_request", lambda _: Reply())
    cleanup = Mock()
    monkeypatch.setattr(storage, "_cleanup_consumer", cleanup)
    with pytest.raises(RuntimeError, match="device identity unavailable"):
        storage.start(SandboxOptions(image="image", container_name="consumer"))
    storage._docker_manager.start.assert_not_called()
    cleanup.assert_called_once_with("consumer")


def test_loop_device_lookup_refuses_replaced_backing(tmp_path, monkeypatch):
    from harnyx_validator.infrastructure.artifact_storage_helper import Request

    pool = DiskPool(tmp_path)
    pool.claimed = True
    pool._save(Slot(index=0, consumer="consumer", device=1, inode=2))
    monkeypatch.setattr(pool, "_mapping", lambda _: (1, 99))
    with pytest.raises(RuntimeError, match="loop identity changed"):
        pool.dispatch(Request(action="device", index=0))


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("missing", [None, "riops", "wiops", "rbps", "wbps"])
def test_io_probe_rejects_missing_or_unlimited_kernel_throttle(tmp_path, version, missing):
    from harnyx_validator.infrastructure.artifact_storage_helper import verify_io_limits

    values = {"riops": "32", "wiops": "32", "rbps": "4194304", "wbps": "4194304"}
    if missing:
        values[missing] = "max" if version == 2 else "0"
    if version == 2:
        (tmp_path / "io.max").write_text("7:8 rbps=99\n7:7 " + " ".join(f"{k}={v}" for k, v in values.items()))
    else:
        (tmp_path / "blkio").mkdir()
        for key, value in values.items():
            direction = "read" if key.startswith("r") else "write"
            (tmp_path / "blkio" / f"blkio.throttle.{direction}_{key[1:]}_device").write_text(f"7:7 {value}\n")
    if missing:
        with pytest.raises(RuntimeError, match="not enforced"):
            verify_io_limits(7, 32, 4194304, tmp_path)
    else:
        verify_io_limits(7, 32, 4194304, tmp_path)


def test_probe_cleanup_does_not_remove_unacquired_helper():
    storage = ArtifactStorageSandboxManager(
        Mock(), ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="image"),
        iops=32, bytes_per_second=4194304,
    )
    storage._run = Mock()
    with pytest.raises(RuntimeError, match="acquisition unconfirmed"):
        storage.finish_probe()
    storage._run.assert_not_called()


def test_probe_cleanup_retains_backing_on_incomplete_claim():
    storage = ArtifactStorageSandboxManager(
        Mock(), ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="image"),
        iops=32, bytes_per_second=4194304,
    )
    storage._helper_started = True
    storage._run = Mock()
    with pytest.raises(RuntimeError, match="claim incomplete"):
        storage.finish_probe()
    storage._run.assert_called_once_with("rm", "-f", storage._helper)


def test_helper_failure_reply_preserves_trace_and_command_stderr():
    import socket
    import subprocess
    import threading

    from harnyx_validator.infrastructure.artifact_storage_helper import MAX_MESSAGE, _serve_connection

    pool = Mock()
    pool.dispatch.side_effect = subprocess.CalledProcessError(1, ["mkfs.ext4"], stderr=b"format rejected")
    server, client = socket.socketpair()
    thread = threading.Thread(target=_serve_connection, args=(pool, server))
    thread.start()
    try:
        with client, client.makefile("rwb") as stream:
            stream.write(Request(action="list").model_dump_json().encode() + b"\n")
            stream.flush()
            reply = Reply.model_validate_json(stream.readline(MAX_MESSAGE))
        assert "CalledProcessError" in reply.error_trace
        assert "format rejected" in reply.error_trace
    finally:
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_uncertain_probe_creation_retains_storage_through_finish(monkeypatch):
    from harnyx_validator.infrastructure.artifact_storage import _Volume

    storage = manager()
    monkeypatch.setattr(storage, "_container", lambda _: None)
    monkeypatch.setattr(storage, "_volume", lambda _: _Volume(
        Name="backing", Mountpoint="/owned", Labels={"ai.harnyx.artifact-storage": "harnyx-artifact-storage"},
    ))
    commands = Mock(return_value="template")
    monkeypatch.setattr(storage, "_run", commands)
    requests = Mock(return_value=Reply())
    monkeypatch.setattr(storage, "_request", requests)
    monkeypatch.setattr(storage, "_prepare", lambda name: Slot(index=0, consumer=name))
    monkeypatch.setattr(storage, "_loop_number", lambda _: 7)
    reclaim = Mock()
    monkeypatch.setattr(storage, "_reclaim", reclaim)
    storage._docker_manager.recreate_with_block_io.side_effect = SandboxStartError(
        "response lost", unremoved_deployment=SandboxDeployment(client=Mock(), identifier="sandbox-storage-probe"),
    )
    with pytest.raises(SandboxStartError):
        storage.recover(sandbox_labels={}, sandbox_name_prefix="sandbox-")
    with pytest.raises(RuntimeError, match="creation outcome uncertain"):
        storage.finish_probe()
    reclaim.assert_not_called()
    assert not any(call.args[0].action == "release" for call in requests.call_args_list)
    assert not any(call.args[0] == "rm" for call in commands.call_args_list)


def test_workspace_preparation_can_overlap_across_live_sandboxes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    storage = manager()
    storage._ready = True
    both_helpers_running = Barrier(2)
    for identifier in ("one", "two"):
        root = tmp_path / identifier
        root.mkdir()
        storage._deployments[identifier] = identifier
        storage._input_roots[identifier] = (root, identifier)
    monkeypatch.setattr(storage, "_run", lambda *args: both_helpers_running.wait(timeout=5))
    with ThreadPoolExecutor(2) as pool:
        jobs = {identifier: pool.submit(storage.prepare_inputs, identifier, ()) for identifier in ("one", "two")}
        for identifier, job in jobs.items():
            storage.release_inputs(identifier, job.result())
    assert not storage._preparing


def test_stop_reclaims_input_directory_after_release_failed(tmp_path, monkeypatch):
    storage = manager()
    storage._state_dir = tmp_path
    directory = tmp_path / "competition-inputs" / "consumer" / "input-dir"
    directory.mkdir(parents=True)
    (directory / "problem.txt").touch()
    storage._deployments["container"] = "consumer"
    storage._workspace_inputs["container", "workspace"] = directory
    with monkeypatch.context() as patch:
        patch.setattr("shutil.rmtree", Mock(side_effect=OSError("filesystem unavailable")))
        with pytest.raises(OSError):
            storage.release_inputs("container", "workspace")
    assert storage._workspace_inputs["container", "workspace"] == directory

    monkeypatch.setattr(storage, "_container", lambda _: None)
    monkeypatch.setattr(storage, "_volume", lambda _: None)
    requests = Mock(return_value=Reply(slots=[Slot(index=0, consumer="consumer")]))
    monkeypatch.setattr(storage, "_request", requests)
    storage._docker_manager.stop.return_value = True
    assert storage.stop(SandboxDeployment(client=Mock(), identifier="container"))
    assert not directory.parent.exists()
    assert requests.call_args.args[0].action == "reclaim"


@pytest.mark.parametrize("finish_launch_first", [True, False])
def test_running_sandbox_can_prepare_during_launch_and_shutdown_waits_for_both(
    tmp_path, monkeypatch, finish_launch_first,
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    storage._deployments["running"] = "running"
    storage._input_roots["running"] = (tmp_path, "running-volume")
    slot = Slot(index=1, consumer="starting")
    monkeypatch.setattr(storage, "_prepare", lambda _: slot)
    monkeypatch.setattr(storage, "_loop_number", lambda _: 7)
    launch_entered, allow_launch = Event(), Event()
    workspace_entered, allow_workspace = Event(), Event()
    reclaim_entered = Event()

    def launch(options):
        launch_entered.set()
        assert allow_launch.wait(5)
        return SandboxDeployment(client=Mock(), identifier="new")

    def run(*args):
        if args[0] == "run":
            workspace_entered.set()
            assert allow_workspace.wait(5)

    def reclaim(_):
        assert allow_launch.is_set() and allow_workspace.is_set()
        reclaim_entered.set()

    storage._docker_manager.start.side_effect = launch
    monkeypatch.setattr(storage, "_run", run)
    monkeypatch.setattr(storage, "_request", lambda _: Reply(slots=[slot]))
    monkeypatch.setattr(storage, "_reclaim", reclaim)

    with ThreadPoolExecutor(max_workers=4) as pool:
        starting = pool.submit(storage.start, SandboxOptions(image="image", container_name="starting"))
        try:
            assert launch_entered.wait(5)
            workspace = pool.submit(storage.prepare_inputs, "running", ())
            assert workspace_entered.wait(5)
            queued = pool.submit(storage.start, SandboxOptions(image="image", container_name="queued"))
            closing = pool.submit(storage.close)
            with storage._preparations:
                assert storage._preparations.wait_for(lambda: not storage._ready, timeout=5)
            with pytest.raises(RuntimeError, match="not ready"):
                storage.prepare_inputs("running", ())
            if finish_launch_first:
                allow_launch.set()
                assert starting.result(timeout=5).identifier == "new"
            else:
                allow_workspace.set()
                assert workspace.result(timeout=5)
            assert not reclaim_entered.is_set()
        finally:
            allow_launch.set()
            allow_workspace.set()
        assert starting.result(timeout=5).identifier == "new"
        assert workspace.result(timeout=5)
        closing.result(timeout=5)
        with pytest.raises(RuntimeError, match="not ready"):
            queued.result(timeout=5)
    storage._docker_manager.start.assert_called_once()
    assert reclaim_entered.is_set()


@pytest.mark.parametrize("prune_raises", [False, True])
def test_recover_prunes_superseded_validator_image_after_replacing_helper(monkeypatch, prune_raises):
    from harnyx_validator.infrastructure.artifact_storage import _Volume

    storage = manager()
    old_image_id = "sha256:old-validator-image"
    labels = {
        "ai.harnyx.artifact-storage": "harnyx-artifact-storage",
        "ai.harnyx.artifact-storage.container": "old-owner",
        "ai.harnyx.artifact-storage.started": "before",
    }
    previous_helper = _Container(
        Id="old-helper",
        Image=old_image_id,
        State=_State(Running=True, StartedAt="before"),
        Config=_Config(Labels=labels),
    )
    probe_slot = Slot(index=0, consumer="sandbox-storage-probe")
    commands: list[tuple[str, ...]] = []

    def container_lookup(name: str) -> _Container | None:
        if name == "harnyx-artifact-storage-helper":
            return previous_helper
        return None

    def run(*args: str, **kwargs: object) -> str:
        del kwargs
        commands.append(args)
        if args[0] == "container" and args[1] == "ls":
            return ""
        return ""

    def request(req: Request) -> Reply:
        if req.action == "owner":
            return Reply()
        if req.action == "list":
            return Reply(slots=[])
        if req.action == "prepare":
            return Reply(slots=[probe_slot])
        if req.action == "device":
            return Reply(loop_number=7)
        return Reply()

    monkeypatch.setattr(storage, "_container", container_lookup)
    monkeypatch.setattr(
        storage,
        "_volume",
        lambda name: _Volume(
            Name=name,
            Mountpoint="/var/lib/docker/volumes/backing/_data",
            Labels={"ai.harnyx.artifact-storage": "harnyx-artifact-storage"},
        )
        if name == "harnyx-artifact-storage-backing"
        else None,
    )
    monkeypatch.setattr(storage, "_run", run)
    monkeypatch.setattr(storage, "_request", request)
    monkeypatch.setattr(storage, "_reclaim", lambda _slot: None)
    storage._docker_manager.cleanup_stale_sandbox_containers.return_value = True
    if prune_raises:
        storage._docker_manager.prune_dangling_images.side_effect = RuntimeError("docker image prune failed")

    storage.recover(sandbox_labels={"app": "sandbox"}, sandbox_name_prefix="sandbox-")

    assert ("rm", "-f", "old-helper") in commands
    storage._docker_manager.prune_dangling_images.assert_called_once_with(
        current_image="sha256:image",
        extra_candidate_ids=(old_image_id,),
    )
    assert storage._ready is True


def test_recover_blocks_when_stale_gate_volume_cleanup_unconfirmed(monkeypatch):
    from types import SimpleNamespace

    storage = manager()
    storage._docker_manager.cleanup_stale_sandbox_containers.return_value = True
    storage._docker_manager.cleanup_stale_gate_volumes.return_value = False
    monkeypatch.setattr(storage, "_container", lambda _: None)
    monkeypatch.setattr(
        storage,
        "_volume",
        lambda name: SimpleNamespace(
            name=name,
            mountpoint="/backing",
            labels={"ai.harnyx.artifact-storage": storage._pool},
            options=None,
        ),
    )
    monkeypatch.setattr(storage, "_run", lambda *args, **kwargs: "")
    monkeypatch.setattr(storage, "_request", lambda req: Reply(owner=None, slots=[]))

    with pytest.raises(RuntimeError, match="stale sandbox gate volume removal unconfirmed"):
        storage.recover(sandbox_labels={"harnyx.sandbox.owner": "validator"}, sandbox_name_prefix="harnyx-sandbox-")
    storage._docker_manager.cleanup_stale_gate_volumes.assert_called_once_with(
        labels={"harnyx.sandbox.owner": "validator"}
    )
    storage._docker_manager.prune_dangling_images.assert_not_called()


def test_read_docker_cgroup_info_parses_fields_and_normalizes_blanks(monkeypatch):
    import subprocess

    from harnyx_validator.infrastructure import artifact_storage as module

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout='{"CgroupVersion": "2", "CgroupDriver": "systemd"}\n', stderr=""
        ),
    )
    info = module.read_docker_cgroup_info()
    assert info.version == "2"
    assert info.driver == "systemd"

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout='{"CgroupVersion": "  ", "CgroupDriver": ""}\n', stderr=""
        ),
    )
    blank = module.read_docker_cgroup_info()
    assert blank.version is None
    assert blank.driver is None


def test_start_falls_back_to_flat_cgroup_once_on_confirmed_cgroup_setup_error(monkeypatch):
    from harnyx_commons.sandbox.docker import CgroupIsolationSetupError

    fallback_errors: list[CgroupIsolationSetupError] = []
    storage = manager()
    storage._on_cgroup_isolation_fallback = fallback_errors.append
    storage._ready = True
    storage._mountpoint = "/backing"
    monkeypatch.setattr(storage, "_prepare", lambda consumer: Slot(index=0, consumer=consumer))
    monkeypatch.setattr(storage, "_loop_number", lambda slot: 7)
    monkeypatch.setattr(storage, "_request", lambda req: Reply(owner=None, slots=[]))

    seen_limits: list[tuple[int, ...] | None] = []
    expected_deployment = SandboxDeployment(client=Mock(), identifier="flat-container")

    def fake_start(opts: SandboxOptions) -> SandboxDeployment:
        seen_limits.append(opts.query_memory_limits_mib)
        if opts.query_memory_limits_mib is not None:
            raise CgroupIsolationSetupError("cgroup_init", "memory.swap.max missing")
        return expected_deployment

    storage._docker_manager.start.side_effect = fake_start

    deployment = storage.start(
        SandboxOptions(
            image="image",
            container_name="miner-sandbox-1",
            query_memory_limits_mib=(384, 384, 384),
        )
    )
    assert deployment is expected_deployment
    assert seen_limits == [(384, 384, 384), None]
    assert len(fallback_errors) == 1
    assert fallback_errors[0].stage == "cgroup_init"


def test_start_never_swallows_sandbox_start_error_into_cgroup_fallback(monkeypatch):
    from harnyx_commons.sandbox.docker import CgroupIsolationSetupError

    fallback_errors: list[CgroupIsolationSetupError] = []
    storage = manager()
    storage._on_cgroup_isolation_fallback = fallback_errors.append
    storage._ready = True
    storage._mountpoint = "/backing"
    monkeypatch.setattr(storage, "_prepare", lambda consumer: Slot(index=0, consumer=consumer))
    monkeypatch.setattr(storage, "_loop_number", lambda slot: 7)

    unremoved = SandboxDeployment(client=Mock(), identifier="stuck-container", gate_volume="stuck-gate")
    err = SandboxStartError("removal unconfirmed", unremoved_deployment=unremoved)
    err.__cause__ = CgroupIsolationSetupError("cgroup_init", "init failed")
    storage._docker_manager.start.side_effect = err

    with pytest.raises(SandboxStartError):
        storage.start(
            SandboxOptions(
                image="image",
                container_name="miner-sandbox-2",
                query_memory_limits_mib=(384, 384, 384),
            )
        )
    assert fallback_errors == []
    assert storage._uncertain_creation is True


def test_queued_start_respects_runtime_fail_open_latch_under_lifecycle_lock(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from harnyx_commons.sandbox.docker import CgroupIsolationSetupError
    from harnyx_validator.runtime.cgroup_probe import CgroupCapabilityState

    capability = CgroupCapabilityState()
    assert capability.enable() is True

    storage = ArtifactStorageSandboxManager(
        Mock(),
        ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="sha256:image"),
        iops=32,
        bytes_per_second=4 * 1024**2,
        should_use_cgroup_isolation=lambda: capability.enabled,
        on_cgroup_isolation_fallback=lambda _exc: capability.disable(),
    )
    storage._ready = True
    storage._mountpoint = "/backing"
    next_slot = 0

    def fake_prepare(consumer: str) -> Slot:
        nonlocal next_slot
        slot = Slot(index=next_slot, consumer=consumer)
        next_slot += 1
        return slot

    monkeypatch.setattr(storage, "_prepare", fake_prepare)
    monkeypatch.setattr(storage, "_loop_number", lambda slot: 7 + slot.index)
    monkeypatch.setattr(storage, "_request", lambda req: Reply(owner=None, slots=[]))

    first_entered = threading.Event()
    allow_first_failure = threading.Event()
    recorded_launches: list[tuple[str, tuple[int, ...] | None]] = []

    def fake_start(opts: SandboxOptions) -> SandboxDeployment:
        recorded_launches.append((opts.container_name, opts.query_memory_limits_mib))
        if opts.container_name == "miner-sandbox-1" and opts.query_memory_limits_mib is not None:
            first_entered.set()
            assert allow_first_failure.wait(timeout=5)
            raise CgroupIsolationSetupError("cgroup_init", "memory.swap.max missing")
        return SandboxDeployment(client=Mock(), identifier=f"id-{opts.container_name}")

    storage._docker_manager.start.side_effect = fake_start

    # Both launches captured isolated SandboxOptions before the first launch failed and latched fallback.
    first_options = SandboxOptions(
        image="image",
        container_name="miner-sandbox-1",
        query_memory_limits_mib=(384, 384, 384),
    )
    second_options = SandboxOptions(
        image="image",
        container_name="miner-sandbox-2",
        query_memory_limits_mib=(384, 384, 384),
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        first_future = pool.submit(storage.start, first_options)
        assert first_entered.wait(timeout=5)
        second_future = pool.submit(storage.start, second_options)
        allow_first_failure.set()
        first_dep = first_future.result(timeout=5)
        second_dep = second_future.result(timeout=5)

    assert first_dep.identifier == "id-miner-sandbox-1"
    assert second_dep.identifier == "id-miner-sandbox-2"
    assert capability.enabled is False
    assert recorded_launches == [
        ("miner-sandbox-1", (384, 384, 384)),
        ("miner-sandbox-1", None),
        ("miner-sandbox-2", None),
    ]


def test_cached_options_transition_from_pending_flat_to_isolated_when_capability_enables(monkeypatch):
    from dataclasses import replace

    from harnyx_validator.runtime.cgroup_probe import CgroupCapabilityState

    capability = CgroupCapabilityState()
    assert capability.mode == "pending"
    assert capability.enabled is False

    storage = ArtifactStorageSandboxManager(
        Mock(),
        ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="sha256:image"),
        iops=32,
        bytes_per_second=4 * 1024**2,
        should_use_cgroup_isolation=lambda: capability.enabled,
    )
    storage._ready = True
    storage._mountpoint = "/backing"
    next_slot = 0

    def fake_prepare(consumer: str) -> Slot:
        nonlocal next_slot
        slot = Slot(index=next_slot, consumer=consumer)
        next_slot += 1
        return slot

    monkeypatch.setattr(storage, "_prepare", fake_prepare)
    monkeypatch.setattr(storage, "_loop_number", lambda slot: 7 + slot.index)
    monkeypatch.setattr(storage, "_request", lambda req: Reply(owner=None, slots=[]))

    recorded_launches: list[tuple[str, tuple[int, ...] | None]] = []

    def fake_start(opts: SandboxOptions) -> SandboxDeployment:
        recorded_launches.append((opts.container_name, opts.query_memory_limits_mib))
        return SandboxDeployment(client=Mock(), identifier=f"id-{opts.container_name}")

    storage._docker_manager.start.side_effect = fake_start

    # Options captured while startup probe is still pending preserve the intended limits.
    cached_options = SandboxOptions(
        image="image",
        container_name="miner-sandbox-pending",
        query_memory_limits_mib=(384, 384, 384),
    )

    storage.start(cached_options)
    assert capability.enable() is True
    storage.start(replace(cached_options, container_name="miner-sandbox-isolated"))
    capability.disable()
    storage.start(replace(cached_options, container_name="miner-sandbox-fallback"))

    assert recorded_launches == [
        ("miner-sandbox-pending", None),
        ("miner-sandbox-isolated", (384, 384, 384)),
        ("miner-sandbox-fallback", None),
    ]


def test_gate_volume_only_sandbox_start_error_reclaims_slot_and_input_dir_after_stop(tmp_path, monkeypatch):
    from harnyx_commons.sandbox.state import ArtifactStateMount

    storage = ArtifactStorageSandboxManager(
        Mock(),
        ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="sha256:image"),
        iops=32,
        bytes_per_second=4 * 1024**2,
        state_dir=tmp_path,
    )
    storage._ready = True
    storage._mountpoint = "/backing"
    active_slots: list[Slot] = []
    helper_actions: list[str] = []
    docker_commands: list[tuple[str, ...]] = []

    def fake_prepare(consumer: str) -> Slot:
        slot = Slot(index=0, consumer=consumer)
        active_slots.append(slot)
        return slot

    def fake_request(req: Request) -> Reply:
        helper_actions.append(req.action)
        if req.action == "list":
            return Reply(slots=list(active_slots))
        if req.action == "reclaim":
            active_slots[:] = [s for s in active_slots if s.index != req.index]
            return Reply()
        return Reply()

    def fake_run(*args: str, **_kwargs: object) -> str:
        docker_commands.append(args)
        return ""

    monkeypatch.setattr(storage, "_prepare", fake_prepare)
    monkeypatch.setattr(storage, "_loop_number", lambda _slot: 7)
    monkeypatch.setattr(storage, "_request", fake_request)
    monkeypatch.setattr(storage, "_run", fake_run)
    monkeypatch.setattr(storage, "_container", lambda _name: None)
    monkeypatch.setattr(storage, "_volume", lambda _name: None)
    monkeypatch.setattr(
        "harnyx_validator.infrastructure.artifact_storage.resolve_artifact_state_mount",
        lambda **_kwargs: ArtifactStateMount(bind_volumes=(), volume_subpaths=()),
    )

    gate_only = SandboxDeployment(client=Mock(), identifier="", gate_volume="miner-sandbox-gate-only-gate")
    storage._docker_manager.start.side_effect = SandboxStartError(
        "gate volume removal unconfirmed",
        unremoved_deployment=gate_only,
    )

    with pytest.raises(SandboxStartError) as raised:
        storage.start(
            SandboxOptions(
                image="image",
                container_name="miner-sandbox-gate-only",
                query_memory_limits_mib=(384, 384, 384),
            )
        )

    input_dir = tmp_path / "competition-inputs" / "miner-sandbox-gate-only"
    assert input_dir.exists()
    assert len(active_slots) == 1
    assert raised.value.unremoved_deployment == gate_only
    assert storage._uncertain_creation is False
    assert storage._uncertain_gate_volumes == {"miner-sandbox-gate-only-gate"}

    # Unconfirmed stop retains the slot, mapping, uncertainty guard, and input directory.
    storage._docker_manager.stop.return_value = False
    assert storage.stop(gate_only) is False
    assert len(active_slots) == 1
    assert input_dir.exists()
    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    # Confirmed gate-volume removal reclaims the exact prepared slot, input directory, and unblocks close().
    storage._docker_manager.stop.return_value = True
    assert storage.stop(gate_only) is True
    assert active_slots == []
    assert not input_dir.exists()
    assert "miner-sandbox-gate-only-gate" not in storage._gate_deployments
    assert storage._uncertain_gate_volumes == set()

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def _tracked_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[ArtifactStorageSandboxManager, list[Slot], list[str], list[tuple[str, ...]]]:
    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    active_slots: list[Slot] = []
    helper_actions: list[str] = []
    docker_commands: list[tuple[str, ...]] = []
    next_index = 0

    def fake_prepare(consumer: str) -> Slot:
        nonlocal next_index
        slot = Slot(index=next_index, consumer=consumer)
        next_index += 1
        active_slots.append(slot)
        return slot

    def fake_request(req: Request) -> Reply:
        helper_actions.append(req.action)
        if req.action == "list":
            return Reply(slots=list(active_slots))
        if req.action == "reclaim":
            active_slots[:] = [slot for slot in active_slots if slot.index != req.index]
            return Reply()
        return Reply()

    def fake_run(*args: str, **_kwargs: object) -> str:
        docker_commands.append(args)
        return ""

    monkeypatch.setattr(storage, "_prepare", fake_prepare)
    monkeypatch.setattr(storage, "_loop_number", lambda slot: 7 + slot.index)
    monkeypatch.setattr(storage, "_request", fake_request)
    monkeypatch.setattr(storage, "_run", fake_run)
    monkeypatch.setattr(storage, "_container", lambda _name: None)
    monkeypatch.setattr(storage, "_volume", lambda _name: None)
    return storage, active_slots, helper_actions, docker_commands


@pytest.mark.parametrize("container_still_exists", [False, True])
def test_failed_stop_on_isolated_deployment_retains_uncertainty_and_recovers_on_retry(
    monkeypatch: pytest.MonkeyPatch,
    container_still_exists: bool,
) -> None:
    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="isolated-cid", gate_volume="isolated-gate")
    storage._docker_manager.start.return_value = deployment

    started = storage.start(
        SandboxOptions(
            image="image",
            container_name="miner-sandbox-isolated",
            query_memory_limits_mib=(384, 384, 384),
        )
    )
    assert started == deployment
    assert len(active_slots) == 1

    if container_still_exists:
        live = _Container(
            Id="isolated-cid",
            State=_State(Running=True, StartedAt="now"),
            Config=_Config(Labels={}),
        )
        monkeypatch.setattr(storage, "_container", lambda _name: live)

    storage._docker_manager.stop.return_value = False
    assert storage.stop(deployment) is False
    assert len(active_slots) == 1
    assert storage._deployments == {"isolated-cid": "miner-sandbox-isolated"}
    assert storage._gate_deployments == {"isolated-gate": "miner-sandbox-isolated"}
    assert storage._uncertain_containers == {"isolated-cid"}
    assert storage._uncertain_gate_volumes == {"isolated-gate"}

    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    # Retry succeeds and clears only this deployment's recorded uncertainty so close() can release.
    monkeypatch.setattr(storage, "_container", lambda _name: None)
    storage._docker_manager.stop.return_value = True
    assert storage.stop(deployment) is True
    assert active_slots == []
    assert storage._uncertain_containers == set()
    assert storage._uncertain_gate_volumes == set()

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def test_failed_stop_on_non_isolated_deployment_retains_uncertainty_until_retry_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="flat-cid")
    storage._docker_manager.start.return_value = deployment

    storage.start(SandboxOptions(image="image", container_name="miner-sandbox-flat"))
    assert len(active_slots) == 1

    storage._docker_manager.stop.return_value = False
    assert storage.stop(deployment) is False
    assert storage._uncertain_containers == {"flat-cid"}
    assert storage._uncertain_gate_volumes == set()

    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    storage._docker_manager.stop.return_value = True
    assert storage.stop(deployment) is True
    assert active_slots == []
    assert storage._uncertain_containers == set()

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def test_successful_stop_on_other_deployment_preserves_uncertainty_from_failed_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    dep_a = SandboxDeployment(client=Mock(), identifier="cid-a", gate_volume="gate-a")
    dep_b = SandboxDeployment(client=Mock(), identifier="cid-b", gate_volume="gate-b")
    storage._docker_manager.start.side_effect = [dep_a, dep_b]

    storage.start(
        SandboxOptions(image="image", container_name="consumer-a", query_memory_limits_mib=(384, 384, 384))
    )
    storage.start(
        SandboxOptions(image="image", container_name="consumer-b", query_memory_limits_mib=(384, 384, 384))
    )
    assert [slot.consumer for slot in active_slots] == ["consumer-a", "consumer-b"]

    storage._docker_manager.stop.return_value = False
    assert storage.stop(dep_a) is False

    storage._docker_manager.stop.return_value = True
    assert storage.stop(dep_b) is True
    assert [slot.consumer for slot in active_slots] == ["consumer-a"]
    assert storage._uncertain_containers == {"cid-a"}
    assert storage._uncertain_gate_volumes == {"gate-a"}

    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert [slot.consumer for slot in active_slots] == ["consumer-a"]
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    assert storage.stop(dep_a) is True
    assert active_slots == []
    assert storage._uncertain_containers == set()
    assert storage._uncertain_gate_volumes == set()

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def test_failed_stop_without_resource_identifiers_or_on_exception_retains_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, _active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    storage._docker_manager.stop.return_value = False
    assert storage.stop(SandboxDeployment(client=Mock(), identifier="", gate_volume=None)) is False
    assert storage._uncertain_stop is True
    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    storage_exc, active_slots_exc, helper_actions_exc, docker_commands_exc = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="exc-cid", gate_volume="exc-gate")
    storage_exc._docker_manager.start.return_value = deployment
    storage_exc.start(
        SandboxOptions(image="image", container_name="consumer-exc", query_memory_limits_mib=(384, 384, 384))
    )
    storage_exc._docker_manager.stop.side_effect = RuntimeError("docker unavailable")
    with pytest.raises(RuntimeError, match="docker unavailable"):
        storage_exc.stop(deployment)
    assert storage_exc._uncertain_containers == {"exc-cid"}
    assert storage_exc._uncertain_gate_volumes == {"exc-gate"}
    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage_exc.close()
    assert len(active_slots_exc) == 1
    assert "release" not in helper_actions_exc
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands_exc


def test_close_waits_for_in_flight_failed_stop_and_retains_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor

    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="race-cid", gate_volume="race-gate")
    storage._docker_manager.start.return_value = deployment
    storage.start(
        SandboxOptions(image="image", container_name="consumer-race", query_memory_limits_mib=(384, 384, 384))
    )

    stop_entered = threading.Event()
    allow_stop_finish = threading.Event()

    def slow_failed_stop(_deployment: SandboxDeployment) -> bool:
        stop_entered.set()
        assert allow_stop_finish.wait(timeout=5)
        return False

    storage._docker_manager.stop.side_effect = slow_failed_stop

    with ThreadPoolExecutor(max_workers=2) as pool:
        stopping = pool.submit(storage.stop, deployment)
        assert stop_entered.wait(timeout=5)
        closing = pool.submit(storage.close)
        with storage._preparations:
            assert storage._preparations.wait_for(lambda: not storage._ready, timeout=5)
        assert not closing.done()
        allow_stop_finish.set()
        assert stopping.result(timeout=5) is False
        with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
            closing.result(timeout=5)

    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands


def test_close_first_retains_storage_when_mapped_gate_volume_survives_absent_container(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from harnyx_validator.infrastructure.artifact_storage import _Volume

    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="close-first-cid", gate_volume="close-first-gate")
    storage._docker_manager.start.return_value = deployment
    storage.start(
        SandboxOptions(image="image", container_name="consumer-close-first", query_memory_limits_mib=(384, 384, 384))
    )
    assert len(active_slots) == 1

    # Container is already absent, but mapped gate volume still exists in Docker when close() wins first.
    surviving_gate = _Volume(Name="close-first-gate", Mountpoint="/var/lib/docker/volumes/close-first-gate/_data")
    monkeypatch.setattr(storage, "_volume", lambda name: surviving_gate if name == "close-first-gate" else None)

    with pytest.raises(RuntimeError, match="gate volumes remain"):
        storage.close()
    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands

    # Once a late stop confirms removal of the gate volume, close() can reclaim and release cleanly.
    monkeypatch.setattr(storage, "_volume", lambda _name: None)
    storage._docker_manager.stop.return_value = True
    assert storage.stop(deployment) is True
    assert active_slots == []
    assert "close-first-gate" not in storage._gate_deployments

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def test_close_first_fails_closed_when_mapped_gate_volume_inspection_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="inspect-err-cid", gate_volume="inspect-err-gate")
    storage._docker_manager.start.return_value = deployment
    storage.start(
        SandboxOptions(image="image", container_name="consumer-inspect-err", query_memory_limits_mib=(384, 384, 384))
    )

    def failing_volume_lookup(name: str) -> None:
        if name == "inspect-err-gate":
            raise RuntimeError("docker volume ls exit 1")
        return None

    monkeypatch.setattr(storage, "_volume", failing_volume_lookup)

    with pytest.raises(RuntimeError, match="gate volume inspect-err-gate removal unconfirmed"):
        storage.close()
    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in docker_commands


def test_close_first_reclaims_and_releases_when_container_and_mapped_gate_volume_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage, active_slots, helper_actions, docker_commands = _tracked_storage(monkeypatch)
    deployment = SandboxDeployment(client=Mock(), identifier="absent-cid", gate_volume="absent-gate")
    storage._docker_manager.start.return_value = deployment
    storage.start(
        SandboxOptions(image="image", container_name="consumer-absent", query_memory_limits_mib=(384, 384, 384))
    )

    checked_volumes: list[str] = []

    def absent_volume_lookup(name: str) -> None:
        checked_volumes.append(name)
        return None

    monkeypatch.setattr(storage, "_volume", absent_volume_lookup)

    storage.close()
    assert "absent-gate" in checked_volumes
    assert active_slots == []
    assert "reclaim" in helper_actions
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in docker_commands


def test_real_docker_manager_stop_gate_volume_failure_retains_uncertainty_and_recovers_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    from harnyx_commons.sandbox.docker import DockerSandboxManager

    container_exists = True
    gate_volume_exists = True
    fail_next_volume_rm = True
    docker_calls: list[tuple[str, ...]] = []

    def fake_command_runner(
        args: list[str],
        **_kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        nonlocal container_exists, gate_volume_exists, fail_next_volume_rm
        docker_calls.append(tuple(args))
        if args[:2] == ["docker", "stop"]:
            if not container_exists:
                raise subprocess.CalledProcessError(1, args, stderr="No such container")
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[:4] == ["docker", "rm", "-f", "-v"]:
            if not container_exists:
                raise subprocess.CalledProcessError(1, args, stderr="No such container")
            container_exists = False
            return subprocess.CompletedProcess(args, 0, stdout=f"{args[4]}\n", stderr="")
        if args[:3] == ["docker", "ps", "-aq"]:
            stdout = "real-cid\n" if container_exists else ""
            return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")
        if args[:3] == ["docker", "volume", "rm"]:
            if fail_next_volume_rm:
                fail_next_volume_rm = False
                raise subprocess.CalledProcessError(1, args, stderr="volume is in use")
            gate_volume_exists = False
            return subprocess.CompletedProcess(args, 0, stdout=f"{args[3]}\n", stderr="")
        if args[:3] == ["docker", "volume", "ls"]:
            stdout = "real-gate\n" if gate_volume_exists else ""
            return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")
        raise AssertionError(f"unexpected docker command: {args}")

    docker_manager = DockerSandboxManager(command_runner=fake_command_runner)
    storage = ArtifactStorageSandboxManager(
        docker_manager,
        ValidatorRuntimeIdentity(container_id="owner", started_at="now", image_id="sha256:image"),
        iops=32,
        bytes_per_second=4 * 1024**2,
    )
    storage._ready = True
    storage._mountpoint = "/backing"
    active_slots: list[Slot] = [Slot(index=0, consumer="consumer-real-boundary")]
    helper_actions: list[str] = []
    helper_docker_commands: list[tuple[str, ...]] = []

    def fake_request(req: Request) -> Reply:
        helper_actions.append(req.action)
        if req.action == "list":
            return Reply(slots=list(active_slots))
        if req.action == "reclaim":
            active_slots[:] = [slot for slot in active_slots if slot.index != req.index]
            return Reply()
        return Reply()

    def fake_run(*args: str, **_kwargs: object) -> str:
        helper_docker_commands.append(args)
        return ""

    monkeypatch.setattr(storage, "_request", fake_request)
    monkeypatch.setattr(storage, "_run", fake_run)
    monkeypatch.setattr(storage, "_container", lambda _name: None)
    monkeypatch.setattr(storage, "_volume", lambda _name: None)

    deployment = SandboxDeployment(client=Mock(), identifier="real-cid", gate_volume="real-gate")
    storage._deployments["real-cid"] = "consumer-real-boundary"
    storage._gate_deployments["real-gate"] = "consumer-real-boundary"

    # First stop: Docker removes the container, then fails to remove the gate volume and confirms it still exists.
    assert storage.stop(deployment) is False
    assert container_exists is False
    assert gate_volume_exists is True
    assert storage._uncertain_containers == {"real-cid"}
    assert storage._uncertain_gate_volumes == {"real-gate"}
    assert len(active_slots) == 1

    with pytest.raises(RuntimeError, match="container creation outcome uncertain"):
        storage.close()
    assert len(active_slots) == 1
    assert "reclaim" not in helper_actions
    assert "release" not in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") not in helper_docker_commands

    # Retry stop: Docker confirms container is already absent, removes the gate volume, and returns True.
    assert storage.stop(deployment) is True
    assert gate_volume_exists is False
    assert active_slots == []
    assert storage._uncertain_containers == set()
    assert storage._uncertain_gate_volumes == set()
    assert "real-cid" not in storage._deployments
    assert "real-gate" not in storage._gate_deployments
    assert ("docker", "volume", "rm", "real-gate") in docker_calls

    storage.close()
    assert "release" in helper_actions
    assert ("rm", "-f", "harnyx-artifact-storage-helper") in helper_docker_commands


def test_unlinked_active_slot_waits_for_async_loop_detach_before_reclaiming(tmp_path, monkeypatch):
    from harnyx_validator.infrastructure import artifact_storage_helper as helper_module

    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer-oom", device=1, inode=2, phase="active")
    pool._save(slot)
    (tmp_path / "slot-0.node").touch()
    checks = iter(([4], [4], []))
    monkeypatch.setattr(helper_module, "_LOOP_DETACH_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(helper_module, "_LOOP_DETACH_POLL_SECONDS", 0.001)
    monkeypatch.setattr(pool, "_matching_loops", lambda _slot: next(checks))

    pool.reclaim(slot)

    assert pool.slots() == []
    assert not (tmp_path / "slot-0.node").exists()


@pytest.mark.parametrize("persists", [False, True])
def test_unlinked_active_slot_polls_through_linux_enxio_loop_rundown(tmp_path, monkeypatch, persists):
    """Linux 6.11+ returns ENXIO from lo_open during Lo_rundown; keep polling instead of aborting or misclassifying."""
    import errno

    from harnyx_validator.infrastructure import artifact_storage_helper as helper_module

    pool = DiskPool(tmp_path)
    slot = Slot(index=0, consumer="consumer-oom", device=1, inode=2, phase="active")
    pool._save(slot)
    (tmp_path / "slot-0.node").touch()
    sys_block = tmp_path / "sys-block"
    sys_block.mkdir()
    (sys_block / "loop4").mkdir()

    monkeypatch.setattr(helper_module, "_LOOP_DETACH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(helper_module, "_LOOP_DETACH_POLL_SECONDS", 0.005)
    monkeypatch.setattr(pool, "_node", lambda path, _number: path.touch())

    real_path = helper_module.Path

    def patched_path(value, *args):
        if str(value) == "/sys/block" and not args:
            return sys_block
        return real_path(value, *args)

    monkeypatch.setattr(helper_module, "Path", patched_path)

    open_calls = 0
    real_open = os.open

    def fake_open(path, flags, *args, **kwargs):
        nonlocal open_calls
        if Path(path).name == "inspect.node" and flags == os.O_RDONLY:
            open_calls += 1
            if persists or open_calls <= 2:
                raise OSError(errno.ENXIO, "loop in rundown")
            return real_open(path, flags, *args, **kwargs)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(helper_module.os, "open", fake_open)
    monkeypatch.setattr(
        helper_module.fcntl,
        "ioctl",
        Mock(side_effect=OSError(errno.ENXIO, "loop unbound")),
    )

    if persists:
        with pytest.raises(RuntimeError, match="still attached"):
            pool.reclaim(slot)
        assert open_calls >= 2
        assert len(pool.slots()) == 1
    else:
        pool.reclaim(slot)
        assert open_calls == 3
        assert pool.slots() == []
        assert not (tmp_path / "slot-0.node").exists()


def test_exhausted_prepare_reclaims_one_unreferenced_slot_after_transient_stop_failure(monkeypatch):
    from harnyx_validator.infrastructure.artifact_storage_helper import ArtifactStorageExhaustedError

    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    active_slots: list[Slot] = [Slot(index=index, consumer=f"consumer-{index}") for index in range(15)]
    for index in range(15):
        storage._deployments[f"cid-{index}"] = f"consumer-{index}"
    transient_detach_lag = True
    reclaim_attempts: list[int] = []

    def fake_request(req: Request, **_kwargs: object) -> Reply:
        nonlocal transient_detach_lag
        if req.action == "list":
            return Reply(slots=list(active_slots))
        if req.action == "reclaim":
            assert req.index is not None
            reclaim_attempts.append(req.index)
            if req.index == 0 and transient_detach_lag:
                transient_detach_lag = False
                raise RuntimeError("artifact storage reclaim: slot 0: missing backing file still attached; retained")
            active_slots[:] = [slot for slot in active_slots if slot.index != req.index]
            return Reply()
        if req.action == "prepare":
            occupied = {slot.index for slot in active_slots}
            available = next((index for index in range(15) if index not in occupied), None)
            if available is None:
                raise ArtifactStorageExhaustedError(
                    "artifact storage prepare: artifact storage exhausted: all 15 slots are occupied"
                )
            assert req.consumer is not None
            allocated = Slot(index=available, consumer=req.consumer)
            active_slots.append(allocated)
            return Reply(slots=[allocated])
        return Reply()

    monkeypatch.setattr(storage, "_request", fake_request)
    monkeypatch.setattr(storage, "_container", lambda _name, **_kwargs: None)
    monkeypatch.setattr(storage, "_volume", lambda _name, **_kwargs: None)
    monkeypatch.setattr(storage, "_run", lambda *_args, **_kwargs: "")
    storage._docker_manager.stop.return_value = True

    # Two containers stop: slot 0 hits transient detach lag; slot 1 is also unreferenced later.
    assert storage.stop(SandboxDeployment(client=Mock(), identifier="cid-0")) is True
    assert len(active_slots) == 15
    assert reclaim_attempts == [0]

    # Next prepare hits typed ArtifactStorageExhaustedError, reclaims slot 0 once, and succeeds.
    prepared = storage._prepare("consumer-15")

    assert prepared == Slot(index=0, consumer="consumer-15")
    assert reclaim_attempts == [0, 0]
    assert len(active_slots) == 15


def test_exhausted_prepare_sweep_is_bounded_and_rotates_past_stuck_slots(monkeypatch):
    from harnyx_validator.infrastructure import artifact_storage as storage_module
    from harnyx_validator.infrastructure.artifact_storage_helper import ArtifactStorageExhaustedError

    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    active_slots: list[Slot] = [Slot(index=index, consumer=f"dead-{index}") for index in range(15)]
    stuck_slots = {0, 1, 2}
    attempted: list[int] = []
    now = [0.0]

    def fake_monotonic() -> float:
        return now[0]

    def fake_request(req: Request, **_kwargs: object) -> Reply:
        if req.action == "list":
            return Reply(slots=list(active_slots))
        if req.action == "reclaim":
            assert req.index is not None
            attempted.append(req.index)
            if req.index in stuck_slots:
                now[0] += 5.0
                raise RuntimeError(f"slot {req.index}: still attached; retained")
            active_slots[:] = [slot for slot in active_slots if slot.index != req.index]
            return Reply()
        if req.action == "prepare":
            occupied = {slot.index for slot in active_slots}
            available = next((index for index in range(15) if index not in occupied), None)
            if available is None:
                raise ArtifactStorageExhaustedError("artifact storage prepare: exhausted")
            assert req.consumer is not None
            allocated = Slot(index=available, consumer=req.consumer)
            active_slots.append(allocated)
            return Reply(slots=[allocated])
        return Reply()

    monkeypatch.setattr(storage_module, "_EXHAUSTED_RECLAIM_BUDGET_SECONDS", 10.0)
    monkeypatch.setattr(storage_module.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(storage, "_request", fake_request)
    monkeypatch.setattr(storage, "_container", lambda _name, **_kwargs: None)
    monkeypatch.setattr(storage, "_volume", lambda _name, **_kwargs: None)
    monkeypatch.setattr(storage, "_run", lambda *_args, **_kwargs: "")

    # Sweep 1 stops after 10s budget (2 x 5s stuck slots: 0, 1) and advances cursor to 2.
    with pytest.raises(ArtifactStorageExhaustedError):
        storage._prepare("consumer-15")
    assert attempted == [0, 1]

    # Sweep 2 starts at slot 2 (stuck, 5s) and immediately reaches and reclaims slot 3 without starvation.
    prepared = storage._prepare("consumer-15")
    assert attempted == [0, 1, 2, 3]
    assert prepared == Slot(index=3, consumer="consumer-15")


def test_exhausted_prepare_enforces_remaining_deadline_into_docker_and_helper(tmp_path, monkeypatch):
    import time

    from harnyx_validator.infrastructure import artifact_storage as storage_module
    from harnyx_validator.infrastructure import artifact_storage_helper as helper_module
    from harnyx_validator.infrastructure.artifact_storage_helper import ArtifactStorageExhaustedError

    storage = manager()
    storage._ready = True
    storage._mountpoint = "/backing"
    now = [100.0]
    seen_timeouts: list[tuple[str, float | None]] = []
    seen_reclaim_requests: list[Request] = []

    def fake_monotonic() -> float:
        return now[0]

    def fake_run(*args: str, data: str | None = None, timeout: float | None = None) -> str:
        seen_timeouts.append((args[0], timeout))
        if args[0] == "exec":
            assert data is not None
            req = Request.model_validate_json(data)
            if req.action == "prepare":
                return Reply(error="exhausted", error_code="exhausted").model_dump_json()
            if req.action == "list":
                now[0] += 3.0
                return Reply(slots=[Slot(index=0, consumer="dead-0")]).model_dump_json()
            if req.action == "reclaim":
                seen_reclaim_requests.append(req)
                return Reply(error="still attached").model_dump_json()
        if args[0] in ("container", "volume"):
            now[0] += 1.0
            return ""
        raise AssertionError(f"unexpected docker args: {args}")

    with monkeypatch.context() as patch:
        patch.setattr(storage_module, "_EXHAUSTED_RECLAIM_BUDGET_SECONDS", 15.0)
        patch.setattr(storage_module.time, "monotonic", fake_monotonic)
        patch.setattr(storage, "_run", fake_run)

        with pytest.raises(ArtifactStorageExhaustedError):
            storage._prepare("consumer-15")

    # Every sweep call receives the shrinking remaining deadline (never 145s).
    sweep_timeouts = [timeout for _cmd, timeout in seen_timeouts[1:]]
    assert sweep_timeouts == [15.0, 12.0, 11.0, 10.0, 9.0]
    assert len(seen_reclaim_requests) == 1
    assert seen_reclaim_requests[0].timeout_seconds == 9.0

    # Helper DiskPool.dispatch enforces Request.timeout_seconds instead of sleeping full 5s.
    pool = DiskPool(tmp_path)
    pool.claimed = True
    pool._save(Slot(index=0, consumer="dead-0", device=1, inode=2, phase="active"))
    monkeypatch.setattr(helper_module, "_LOOP_DETACH_TIMEOUT_SECONDS", 5.0)
    monkeypatch.setattr(helper_module, "_LOOP_DETACH_POLL_SECONDS", 0.005)
    monkeypatch.setattr(pool, "_matching_loops", lambda _slot: [4])
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="still attached"):
        pool.dispatch(Request(action="reclaim", index=0, timeout_seconds=0.03))
    assert time.monotonic() - started < 1.0


def test_helper_reclaim_passes_remaining_budget_to_losetup(tmp_path, monkeypatch):
    from harnyx_validator.infrastructure import artifact_storage_helper as helper_module

    pool = DiskPool(tmp_path)
    pool.claimed = True
    image = tmp_path / "slot-0.img"
    image.write_bytes(b"data")
    info = image.stat()
    slot = Slot(index=0, consumer="dead-0", device=info.st_dev, inode=info.st_ino, phase="attached")
    pool._save(slot)
    losetup_timeouts: list[float] = []
    loop_checks = iter(([4], []))

    def fake_run(*args: str, timeout: float = 120.0) -> None:
        if args and args[0] == "losetup":
            losetup_timeouts.append(timeout)

    monkeypatch.setattr(helper_module, "_run", fake_run)
    monkeypatch.setattr(pool, "_node", lambda path, _number: path.touch())
    monkeypatch.setattr(pool, "_mapping", lambda _node: (info.st_dev, info.st_ino))
    monkeypatch.setattr(pool, "_matching_loops", lambda _slot: next(loop_checks))

    pool.dispatch(Request(action="reclaim", index=0, timeout_seconds=1.25))

    assert len(losetup_timeouts) == 1
    assert 0.0 < losetup_timeouts[0] <= 1.25
    assert pool.slots() == []


def test_request_maps_exhausted_reply_error_code_to_typed_exception(monkeypatch):
    from harnyx_validator.infrastructure.artifact_storage_helper import ArtifactStorageExhaustedError

    storage = manager()
    reply = Reply(
        error="ArtifactStorageExhaustedError: artifact storage exhausted: all 15 slots are occupied",
        error_code="exhausted",
    )
    monkeypatch.setattr(storage, "_run", lambda *_args, **_kwargs: reply.model_dump_json())

    with pytest.raises(ArtifactStorageExhaustedError, match="all 15 slots"):
        storage._request(Request(action="prepare", consumer="consumer-15"))
