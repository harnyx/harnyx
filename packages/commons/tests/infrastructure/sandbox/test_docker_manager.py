"""Behavior tests for the Commons-owned Docker sandbox lifecycle."""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass
from subprocess import CompletedProcess

import httpx
import pytest

import harnyx_commons.sandbox.docker as docker_module
from harnyx_commons.sandbox.docker import (
    DockerSandboxManager,
    HttpSandboxClient,
    SandboxOptions,
    resolve_sandbox_host_container_url,
)
from harnyx_commons.sandbox.manager import SandboxDeployment, SandboxStartError
from harnyx_commons.sandbox.options import ReadonlyVolumeSubpathMount

_HOST_CONTAINER_URL = "http://127.0.0.1:1"


@dataclass
class DummyClient:
    base_url: str
    host_container_url: str | None
    closed: bool = False

    def invoke(self, *args, **kwargs):  # pragma: no cover - not used in test
        raise NotImplementedError

    def close(self) -> None:
        self.closed = True


class RecordingRunner:
    def __init__(self) -> None:
        self.commands: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, args: list[str], **kwargs: object):
        self.commands.append((list(args), dict(kwargs)))
        stdout = ""
        if args[:2] == ["docker", "run"] and "-d" in args:
            stdout = "container123\n"
        elif args[:2] == ["docker", "inspect"]:
            stdout = inspect_container_stdout(ip_address="172.18.0.2")
        return subprocess_completed(args, stdout)


def subprocess_completed(args: list[str], stdout: str) -> CompletedProcess[str]:
    return CompletedProcess(args=args, returncode=0, stdout=stdout, stderr="")


def inspect_container_stdout(
    *,
    ip_address: str = "172.19.0.2",
    network: str = "harnyx-net",
    status: str = "running",
    exit_code: int = 0,
    error: str = "",
) -> str:
    return (
        json.dumps(
            {
                "State": {
                    "Status": status,
                    "ExitCode": exit_code,
                    "Error": error,
                },
                "NetworkSettings": {
                    "Networks": {
                        network: {
                            "IPAddress": ip_address,
                        }
                    },
                },
            }
        )
        + "\n"
    )


def test_http_sandbox_client_default_timeout_exceeds_entrypoint_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeAsyncClient:
        def __init__(self, *, base_url: str, timeout: float, limits: httpx.Limits) -> None:
            captured["base_url"] = base_url
            captured["timeout"] = timeout
            captured["limits"] = limits

        async def aclose(self) -> None:
            return None

    monkeypatch.setattr(docker_module.httpx, "AsyncClient", FakeAsyncClient)

    client = HttpSandboxClient(
        "http://sandbox",
        control_token="control-test",  # noqa: S106 - test credential
    )
    try:
        assert captured == {
            "base_url": "http://sandbox",
            "timeout": 310.0,
            "limits": httpx.Limits(max_keepalive_connections=0),
        }
    finally:
        client.close()


def test_docker_sandbox_manager_builds_commands(monkeypatch) -> None:
    runner = RecordingRunner()
    created_clients: list[DummyClient] = []

    def client_factory(base_url: str, host_container_url: str | None, control_token: str) -> DummyClient:
        client = DummyClient(base_url, host_container_url)
        created_clients.append(client)
        return client

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        published_port_bind_host="127.0.0.1",
        command_runner=runner,
        client_factory=client_factory,
    )

    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=9000,
        container_port=8000,
        env={"EXAMPLE": "value"},
        labels={"harnyx.sandbox.owner": "validator"},
        network="harnyx-net",
        volumes=(("/host/agent.py", "/workspace/agent.py", "ro"),),
        volume_subpath_mounts=(
            ReadonlyVolumeSubpathMount(
                source="validator-state",
                subpath="agents/selected",
                target="/workspace/state/agents/selected",
            ),
        ),
        extra_hosts=(("host.docker.internal", "host-gateway"),),
        seccomp_profile="/workspace/runtime-seccomp.json",
        host_container_url=_HOST_CONTAINER_URL,
    )

    deployment = manager.start(options)
    assert isinstance(deployment, SandboxDeployment)
    assert deployment.identifier == "container123"
    assert deployment.base_url == "http://127.0.0.1:9000"
    assert isinstance(deployment.client, DummyClient)
    assert deployment.client.host_container_url == options.host_container_url

    run_args, run_kwargs = runner.commands[0]
    assert run_args[:4] == [
        "docker",
        "run",
        "--pull",
        options.pull_policy,
    ]
    assert run_args[4:7] == ["-d", "--name", "sandbox-demo"]
    assert run_args[run_args.index("-p") + 1] == "127.0.0.1:9000:8000"
    assert "--network" in run_args
    assert "-e" in run_args
    assert ["--label", "harnyx.sandbox.owner=validator"] == run_args[
        run_args.index("--label") : run_args.index("--label") + 2
    ]
    assert run_args[run_args.index("-v") + 1] == "/host/agent.py:/workspace/agent.py:ro"
    assert run_args[run_args.index("--mount") + 1] == (
        "type=volume,src=validator-state,dst=/workspace/state/agents/selected,"
        "volume-subpath=agents/selected,readonly"
    )
    assert run_args[run_args.index("--add-host") + 1] == "host.docker.internal:host-gateway"
    assert run_args[run_args.index("--security-opt") + 1] == "seccomp=/workspace/runtime-seccomp.json"
    assert run_args[-1] == options.image
    assert run_kwargs["capture_output"] is True
    assert run_kwargs["text"] is True

    manager.stop(deployment)
    stop_args, stop_kwargs = runner.commands[1]
    assert stop_args == ["docker", "stop", "-t", "5", "container123"]
    rm_args, rm_kwargs = next((args, kw) for args, kw in runner.commands if args[:2] == ["docker", "rm"])
    assert rm_args == ["docker", "rm", "-f", "-v", "container123"]
    assert deployment.client.closed is True
    assert created_clients[0].closed is True
    assert stop_kwargs["capture_output"] is True
    assert rm_kwargs["capture_output"] is True


def test_docker_sandbox_manager_can_skip_container_log_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = RecordingRunner()
    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        command_runner=runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
        log_consumer=lambda _line: None,
    )
    monkeypatch.setattr(
        manager,
        "_start_log_stream",
        lambda _container_id: pytest.fail("container log stream must remain disabled"),
    )
    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_container_url=_HOST_CONTAINER_URL,
        include_container_logs=False,
    )

    deployment = manager.start(options)

    manager.stop(deployment)


@pytest.mark.parametrize(
    ("removal_failure", "existence", "expected_removal_confirmed"),
    [
        ("error", "absent", True),
        ("timeout", "present", False),
        ("error", "uncertain", False),
    ],
)
def test_docker_sandbox_manager_confirms_disposition_after_failed_removal(
    removal_failure: str,
    existence: str,
    expected_removal_confirmed: bool,
) -> None:
    client = DummyClient("http://sandbox", None)

    def command_runner(args: list[str], **kwargs: object):
        del kwargs
        if args == ["docker", "stop", "container123"]:
            return subprocess_completed(args, "")
        if args == ["docker", "rm", "-f", "-v", "container123"]:
            if removal_failure == "timeout":
                raise subprocess.TimeoutExpired(cmd=args, timeout=120)
            raise subprocess.CalledProcessError(returncode=1, cmd=args, stderr="No such container")
        if args == ["docker", "ps", "-aq", "--filter", "id=container123"]:
            if existence == "uncertain":
                raise subprocess.TimeoutExpired(cmd=args, timeout=120)
            return subprocess_completed(args, "container123\n" if existence == "present" else "")
        if args == ["docker", "ps", "-aq", "--filter", "name=^/container123$"]:
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(
        docker_binary="docker",
        command_runner=command_runner,
    )
    deployment = SandboxDeployment(client=client, identifier="container123")

    assert manager.stop(deployment) is expected_removal_confirmed

    assert client.closed is True


def test_pull_policy_always_retries_docker_pull_before_local_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module.time, "sleep", lambda _seconds: None)
    commands: list[list[str]] = []
    pull_attempts = 0

    def command_runner(args: list[str], **kwargs: object):
        nonlocal pull_attempts
        del kwargs
        commands.append(list(args))
        if args == ["docker", "pull", "harnyx/sandbox:demo"]:
            pull_attempts += 1
            if pull_attempts == 1:
                raise subprocess.CalledProcessError(
                    returncode=1,
                    cmd=args,
                    stderr="lookup auth.docker.io: i/o timeout",
                )
            return subprocess_completed(args, "")
        if args[:2] == ["docker", "run"]:
            return subprocess_completed(args, "container123\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        command_runner=command_runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
    )
    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="always",
        host_port=9000,
        container_port=8000,
        network="harnyx-net",
        host_container_url=_HOST_CONTAINER_URL,
    )

    deployment = manager.start(options)

    assert deployment.identifier == "container123"
    assert commands[:2] == [
        ["docker", "pull", "harnyx/sandbox:demo"],
        ["docker", "pull", "harnyx/sandbox:demo"],
    ]
    run_args = commands[2]
    assert run_args[:4] == ["docker", "run", "--pull", "never"]
    assert "--rm" not in run_args


def test_docker_sandbox_manager_requires_every_label_and_removes_legacy_prefix_matches() -> None:
    commands: list[list[str]] = []
    removed = False

    def command_runner(args: list[str], **kwargs: object):
        nonlocal removed
        commands.append(list(args))
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True
        assert kwargs["check"] is True
        if args == ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.managed=true"]:
            return subprocess_completed(args, "other-managed\n" if removed else "new-labeled\nother-managed\n")
        if args == ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.owner=validator"]:
            return subprocess_completed(args, "" if removed else "new-labeled\n")
        if args == ["docker", "ps", "-aq", "--filter", "name=^/harnyx-sandbox-"]:
            return subprocess_completed(
                args,
                "" if removed else "old-created\nold-dead\nold-exited\nold-running\nnew-labeled\n",
            )
        if args == [
            "docker",
            "rm",
            "-f",
            "-v",
            "new-labeled",
            "old-created",
            "old-dead",
            "old-exited",
            "old-running",
        ]:
            removed = True
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", command_runner=command_runner)

    removal_confirmed = manager.cleanup_stale_sandbox_containers(
        labels={"harnyx.sandbox.managed": "true", "harnyx.sandbox.owner": "validator"},
        name_prefix="harnyx-sandbox-",
    )

    assert removal_confirmed is True
    assert [cmd for cmd in commands if cmd[1:3] != ["container", "inspect"]] == [
        ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.managed=true"],
        ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.owner=validator"],
        ["docker", "ps", "-aq", "--filter", "name=^/harnyx-sandbox-"],
        ["docker", "rm", "-f", "-v", "new-labeled", "old-created", "old-dead", "old-exited", "old-running"],
        ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.managed=true"],
        ["docker", "ps", "-aq", "--filter", "label=harnyx.sandbox.owner=validator"],
        ["docker", "ps", "-aq", "--filter", "name=^/harnyx-sandbox-"],
    ]


@pytest.mark.parametrize(
    ("disposition", "removal_confirmed"),
    [
        ("absent", False),
        ("removed", True),
        ("present", False),
        ("uncertain", False),
    ],
)
def test_docker_run_timeout_always_retains_uncertain_named_deployment(
    monkeypatch: pytest.MonkeyPatch,
    disposition: str,
    removal_confirmed: bool,
) -> None:
    def command_runner(args: list[str], **kwargs: object):
        del kwargs
        if args[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=args, timeout=120)
        if args == ["docker", "ps", "-aq", "--filter", "name=^/sandbox-demo$"]:
            return subprocess_completed(args, "container123\n" if disposition == "present" else "")
        if args == ["docker", "rm", "-f", "-v", "sandbox-demo"]:
            if removal_confirmed:
                return subprocess_completed(args, "")
            raise subprocess.CalledProcessError(returncode=1, cmd=args, stderr="docker unavailable")
        if args == ["docker", "ps", "-aq", "--filter", "id=sandbox-demo"]:
            if disposition == "uncertain":
                raise subprocess.TimeoutExpired(cmd=args, timeout=120)
            if disposition == "present":
                return subprocess_completed(args, "container123\n")
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", command_runner=command_runner)
    monkeypatch.setattr(manager, "_write_failure_diagnostics", lambda **_kwargs: None)
    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
    )

    with pytest.raises(SandboxStartError) as raised:
        manager._run_container(["docker", "run", "--name", "sandbox-demo"], options)

    assert raised.value.unremoved_deployment.identifier == "sandbox-demo"


def test_docker_sandbox_manager_logs_and_continues_when_stale_list_fails(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="harnyx_commons.sandbox.docker")

    def command_runner(args: list[str], **kwargs: object):
        raise subprocess.CalledProcessError(returncode=1, cmd=args, stderr="docker unavailable")

    manager = DockerSandboxManager(docker_binary="docker", command_runner=command_runner)

    removal_confirmed = manager.cleanup_stale_sandbox_containers(
        labels={"harnyx.sandbox.managed": "true", "harnyx.sandbox.owner": "validator"},
        name_prefix="harnyx-sandbox-",
    )

    assert removal_confirmed is False
    assert "failed to remove stale sandbox containers" in caplog.text


def test_docker_sandbox_manager_logs_and_continues_when_stale_cleanup_fails(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, logger="harnyx_commons.sandbox.docker")

    def command_runner(args: list[str], **kwargs: object):
        if args[1:3] == ["ps", "-aq"]:
            return subprocess_completed(args, "stale-container\n")
        raise subprocess.CalledProcessError(returncode=1, cmd=args, stderr="remove failed")

    manager = DockerSandboxManager(docker_binary="docker", command_runner=command_runner)

    removal_confirmed = manager.cleanup_stale_sandbox_containers(
        labels={"harnyx.sandbox.managed": "true", "harnyx.sandbox.owner": "validator"},
        name_prefix="harnyx-sandbox-",
    )

    assert removal_confirmed is False
    assert "failed to remove stale sandbox containers" in caplog.text


def test_docker_sandbox_manager_does_not_use_probe_host_as_bind_host() -> None:
    runner = RecordingRunner()
    created_clients: list[DummyClient] = []

    def client_factory(base_url: str, host_container_url: str | None, control_token: str) -> DummyClient:
        client = DummyClient(base_url, host_container_url)
        created_clients.append(client)
        return client

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="host.docker.internal",
        command_runner=runner,
        client_factory=client_factory,
    )

    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=9000,
        container_port=8000,
        network="harnyx-net",
        host_container_url=_HOST_CONTAINER_URL,
    )

    deployment = manager.start(options)

    run_args, _ = runner.commands[0]
    assert run_args[8] == "9000:8000"
    assert "host.docker.internal:9000:8000" not in run_args
    assert deployment.base_url == "http://host.docker.internal:9000"
    assert created_clients[0].base_url == "http://host.docker.internal:9000"


def test_docker_manager_skips_port_mapping_when_host_port_missing() -> None:
    runner = RecordingRunner()

    def client_factory(base_url: str, host_container_url: str | None, control_token: str) -> DummyClient:
        return DummyClient(base_url, host_container_url)

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        command_runner=runner,
        client_factory=client_factory,
    )

    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=None,
        container_port=8000,
        network="harnyx-net",
        host_container_url=_HOST_CONTAINER_URL,
    )

    deployment = manager.start(options)
    run_args, _ = runner.commands[0]
    assert "-p" not in run_args
    assert "--network" in run_args
    assert deployment.base_url == "http://172.18.0.2:8000"
    manager.stop(deployment)


class SequencedInspectRunner:
    def __init__(self, inspect_stdout: list[str]) -> None:
        self._inspect_stdout = list(inspect_stdout)
        self.commands: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, args: list[str], **kwargs: object):
        self.commands.append((list(args), dict(kwargs)))
        if args[:2] == ["docker", "run"] and "-d" in args:
            return subprocess_completed(args, "container123\n")
        if args[:2] == ["docker", "inspect"]:
            assert args[-1] == "container123"
            if not self._inspect_stdout:
                raise AssertionError("unexpected docker inspect call")
            return subprocess_completed(args, self._inspect_stdout.pop(0))
        if args[:2] == ["docker", "stop"]:
            return subprocess_completed(args, "")
        if args[:2] == ["docker", "rm"]:
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    @property
    def inspect_commands(self) -> list[tuple[list[str], dict[str, object]]]:
        return [(args, kwargs) for args, kwargs in self.commands if args[:2] == ["docker", "inspect"]]


def _internal_network_options() -> SandboxOptions:
    return SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=None,
        container_port=8000,
        network="harnyx-net",
        host_container_url=_HOST_CONTAINER_URL,
    )


def test_docker_manager_waits_for_container_ip_before_internal_network_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module.time, "sleep", lambda _seconds: None)
    runner = SequencedInspectRunner(
        [
            inspect_container_stdout(ip_address=""),
            inspect_container_stdout(ip_address="172.19.0.2"),
        ]
    )

    def client_factory(base_url: str, host_container_url: str | None, control_token: str) -> DummyClient:
        return DummyClient(base_url, host_container_url)

    manager = DockerSandboxManager(command_runner=runner, client_factory=client_factory)

    deployment = manager.start(_internal_network_options())

    assert deployment.base_url == "http://172.19.0.2:8000"
    assert len(runner.inspect_commands) == 2


def test_docker_manager_waits_when_configured_network_is_not_attached_yet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module.time, "sleep", lambda _seconds: None)
    runner = SequencedInspectRunner(
        [
            inspect_container_stdout(network="other-net", ip_address="172.18.0.2"),
            inspect_container_stdout(ip_address="172.19.0.2"),
        ]
    )

    manager = DockerSandboxManager(
        command_runner=runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
    )

    deployment = manager.start(_internal_network_options())

    assert deployment.base_url == "http://172.19.0.2:8000"
    assert len(runner.inspect_commands) == 2


def test_docker_manager_network_readiness_uses_container_id_and_classifies_early_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module, "_CONTAINER_IP_READY_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(docker_module, "_CONTAINER_IP_READY_POLL_INTERVAL_SECONDS", 0.001)
    runner = SequencedInspectRunner([inspect_container_stdout(status="exited", exit_code=137, error="startup failed")])
    manager = DockerSandboxManager(
        command_runner=runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
    )

    with pytest.raises(RuntimeError, match="sandbox container exited before readiness"):
        manager.start(_internal_network_options())

    inspect_commands = [args for args, _ in runner.inspect_commands]
    assert inspect_commands == [
        ["docker", "inspect", "--format", "{{json .}}", "container123"],
    ]
    assert any(args == ["docker", "rm", "-f", "-v", "container123"] for args, _ in runner.commands)


def test_docker_manager_network_readiness_inspect_command_failure_is_not_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module.time, "sleep", lambda _seconds: None)
    commands: list[list[str]] = []

    def command_runner(args: list[str], **kwargs: object):
        del kwargs
        commands.append(list(args))
        if args[:2] == ["docker", "run"]:
            return subprocess_completed(args, "container123\n")
        if args[:2] == ["docker", "inspect"]:
            raise subprocess.CalledProcessError(returncode=1, cmd=args, stderr="No such object")
        if args[:2] in (["docker", "stop"], ["docker", "rm"]):
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(
        command_runner=command_runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
    )

    with pytest.raises(RuntimeError, match="docker inspect failed while resolving sandbox network"):
        manager.start(_internal_network_options())

    inspect_commands = [args for args in commands if args[:2] == ["docker", "inspect"]]
    assert inspect_commands == [
        ["docker", "inspect", "--format", "{{json .}}", "container123"],
    ]


def test_docker_manager_bounds_each_container_ip_inspect_poll(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module.time, "sleep", lambda _seconds: None)
    inspect_timeouts: list[float] = []
    calls: list[list[str]] = []

    def command_runner(args: list[str], **kwargs: object):
        calls.append(list(args))
        if args[:2] == ["docker", "run"] and "-d" in args:
            return subprocess_completed(args, "container123\n")
        if args[:2] == ["docker", "inspect"]:
            inspect_timeouts.append(float(kwargs["timeout"]))
            if len(inspect_timeouts) == 1:
                raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs["timeout"])
            return subprocess_completed(args, inspect_container_stdout(ip_address="172.19.0.2"))
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(
        command_runner=command_runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
        command_timeout_seconds=120.0,
    )

    deployment = manager.start(_internal_network_options())

    assert deployment.base_url == "http://172.19.0.2:8000"
    assert len(inspect_timeouts) == 2
    assert inspect_timeouts[0] <= docker_module._CONTAINER_IP_READY_TIMEOUT_SECONDS
    assert calls[0][:2] == ["docker", "run"]


def test_docker_manager_cleans_up_when_container_ip_never_becomes_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(docker_module, "_CONTAINER_IP_READY_TIMEOUT_SECONDS", 0.001)
    monkeypatch.setattr(docker_module, "_CONTAINER_IP_READY_POLL_INTERVAL_SECONDS", 0.001)
    runner = SequencedInspectRunner([inspect_container_stdout(ip_address="")] * 100)
    manager = DockerSandboxManager(
        command_runner=runner,
        client_factory=lambda base_url, host_container_url, control_token: DummyClient(base_url, host_container_url),
    )

    with pytest.raises(RuntimeError, match="invalid IP address for network: harnyx-net"):
        manager.start(_internal_network_options())

    assert any(args == ["docker", "stop", "-t", "5", "container123"] for args, _ in runner.commands)
    assert any(args == ["docker", "rm", "-f", "-v", "container123"] for args, _ in runner.commands)


def test_docker_manager_requires_network_when_host_port_missing() -> None:
    manager = DockerSandboxManager()
    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=None,
        host_container_url=_HOST_CONTAINER_URL,
    )
    with pytest.raises(ValueError):
        manager.start(options)


def test_start_cleans_up_container_on_healthz_failure(monkeypatch) -> None:
    runner = RecordingRunner()
    created_clients: list[DummyClient] = []

    def client_factory(base_url: str, host_container_url: str | None, control_token: str) -> DummyClient:
        client = DummyClient(base_url, host_container_url)
        created_clients.append(client)
        return client

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        command_runner=runner,
        client_factory=client_factory,
    )

    def fail_healthz(*args, **kwargs) -> None:
        raise RuntimeError("healthz timeout")

    monkeypatch.setattr(manager, "_wait_for_healthz", fail_healthz)

    options = SandboxOptions(
        image="harnyx/sandbox:demo",
        container_name="sandbox-demo",
        pull_policy="missing",
        host_port=9000,
        container_port=8000,
        wait_for_healthz=True,
        network="harnyx-net",
        host_container_url=_HOST_CONTAINER_URL,
    )

    with pytest.raises(RuntimeError, match="healthz timeout"):
        manager.start(options)

    run_args, _ = runner.commands[0]
    assert run_args[4:7] == ["-d", "--name", "sandbox-demo"]
    stop_args, _ = runner.commands[1]
    assert stop_args == ["docker", "stop", "-t", "5", "container123"]
    rm_args, _ = next((args, kw) for args, kw in runner.commands if args[:2] == ["docker", "rm"])
    assert rm_args == ["docker", "rm", "-f", "-v", "container123"]
    assert created_clients[0].closed is True


def test_resolve_sandbox_host_container_url_falls_back_to_mountinfo_container_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_hostname = "6aadabeb0b48"
    live_container_id = "7ffe3b2775de"
    calls: list[str] = []

    def fake_exists(self) -> bool:
        return str(self) == "/.dockerenv"

    def fake_read_text(self, *, encoding: str = "utf-8") -> str:
        assert encoding == "utf-8"
        if str(self) != "/proc/self/mountinfo":
            raise AssertionError(f"unexpected read_text path: {self}")
        return (
            "1533 1522 8:1 "
            f"/var/lib/docker/containers/{live_container_id}/hostname "
            "/etc/hostname rw,relatime - ext4 /dev/sda1 rw,commit=30\n"
        )

    def fake_run(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        calls.append(args[-1])
        if args[-1] == stale_hostname:
            raise subprocess.CalledProcessError(
                returncode=1,
                cmd=args,
                stderr=f"error: no such object: {stale_hostname}",
            )
        if args[-1] == live_container_id:
            return subprocess_completed(args, '{"harnyx-net":{"IPAddress":"172.19.0.2"}}\n')
        raise AssertionError(f"unexpected docker target: {args[-1]}")

    monkeypatch.setenv("HOSTNAME", stale_hostname)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(docker_module.Path, "exists", fake_exists)
    monkeypatch.setattr(docker_module.Path, "read_text", fake_read_text)
    monkeypatch.setattr(docker_module.subprocess, "run", fake_run)

    result = resolve_sandbox_host_container_url(
        docker_binary="docker",
        sandbox_network="harnyx-net",
        rpc_port=8100,
    )

    assert result == "http://172.19.0.2:8100"
    assert calls == [stale_hostname, live_container_id]


def test_resolve_sandbox_host_container_url_raises_when_hostname_and_mountinfo_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stale_hostname = "6aadabeb0b48"

    def fake_exists(self) -> bool:
        return str(self) == "/.dockerenv"

    def fake_read_text(self, *, encoding: str = "utf-8") -> str:
        assert encoding == "utf-8"
        if str(self) != "/proc/self/mountinfo":
            raise AssertionError(f"unexpected read_text path: {self}")
        return "1522 1498 0:95 / / rw,relatime - overlay overlay rw\n"

    def fake_run(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=args,
            stderr=f"error: no such object: {stale_hostname}",
        )

    monkeypatch.setenv("HOSTNAME", stale_hostname)
    monkeypatch.delenv("KUBERNETES_SERVICE_HOST", raising=False)
    monkeypatch.setattr(docker_module.Path, "exists", fake_exists)
    monkeypatch.setattr(docker_module.Path, "read_text", fake_read_text)
    monkeypatch.setattr(docker_module.subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match=f"container={stale_hostname}"):
        resolve_sandbox_host_container_url(
            docker_binary="docker",
            sandbox_network="harnyx-net",
            rpc_port=8100,
        )


def test_each_container_receives_only_its_clients_control_credential() -> None:
    runner = RecordingRunner()
    credentials = []

    def factory(base_url, host_container_url, control_token):
        credentials.append(control_token)
        return DummyClient(base_url, host_container_url)

    manager = DockerSandboxManager(command_runner=runner, client_factory=factory)
    for name in ("first", "second"):
        manager.start(
            SandboxOptions(
                image="test",
                container_name=name,
                host_port=9000,
                host_container_url=_HOST_CONTAINER_URL,
            )
        )
    configured = [
        arg.split("=", 1)[1]
        for args, _kwargs in runner.commands
        if args[1] == "run"
        for arg in args
        if arg.startswith("SANDBOX_CONTROL_TOKEN=")
    ]
    assert configured == credentials
    assert len(set(credentials)) == 2


def test_start_removes_container_even_when_client_cleanup_raises(monkeypatch):
    """Observer teardown failure must retain cleanup ownership and still attempt physical removal."""
    runner = RecordingRunner()

    class FailingCloseClient(DummyClient):
        def close(self):
            raise RuntimeError("observer did not stop")

    client = FailingCloseClient("http://sandbox.local", _HOST_CONTAINER_URL)
    manager = DockerSandboxManager(command_runner=runner)
    monkeypatch.setattr(manager, "_ready_client", lambda *args, **kwargs: (client.base_url, client))

    def fail(*args):
        raise RuntimeError("startup failed")

    monkeypatch.setattr(manager, "_post_launch_steps", fail)
    with pytest.raises(SandboxStartError) as failure:
        manager.start(SandboxOptions(image="test", container_name="test", host_container_url=_HOST_CONTAINER_URL))
    assert failure.value.unremoved_deployment.client is client
    assert any(args[1] == "rm" for args, kwargs in runner.commands)


def test_container_removal_leaves_named_storage_lifecycle_to_owner():
    runner = RecordingRunner()
    manager = DockerSandboxManager(docker_binary="docker", command_runner=runner)
    assert manager._best_effort_remove("owned-container")
    commands = [args for args, _ in runner.commands]
    assert ["docker", "rm", "-f", "-v", "owned-container"] in commands
    assert not any(args[1] == "volume" for args in commands)


@pytest.mark.parametrize("failure", [None, "configure", "start"])
def test_block_io_is_installed_before_start_and_failed_setup_is_removed(monkeypatch, failure):
    from harnyx_commons.sandbox.options import BlockIOLimits

    events = []

    def runner(args, **kwargs):
        events.append(args[1])
        if args[1] == "start" and failure == "start":
            raise subprocess.CalledProcessError(1, args, stderr="start failed")
        return subprocess_completed(args, "created-id" if args[1] == "create" else "")

    manager = DockerSandboxManager(command_runner=runner)
    monkeypatch.setattr(manager, "_write_failure_diagnostics", lambda **kwargs: None)

    def configure(container, limits):
        events.append("configure")
        assert container == "created-id"
        assert limits.device == "/owned/slot.node"
        if failure == "configure":
            raise RuntimeError("API unavailable")
        return "created-id"

    monkeypatch.setattr(manager, "recreate_with_block_io", configure)
    options = SandboxOptions(
        image="image", container_name="consumer", pull_policy="never",
        extra_args=("--read-only",), block_io_limits=BlockIOLimits("/owned/slot.node", 32, 4194304),
    )
    if failure:
        with pytest.raises((RuntimeError, subprocess.CalledProcessError)):
            manager._launch_container(options)
        assert events[-1] == "rm"
        if failure == "configure":
            assert "start" not in events
    else:
        assert manager._launch_container(options) == "created-id"
        assert events == ["create", "configure", "start"]


def test_block_io_create_conflict_does_not_remove_existing_container(monkeypatch):
    from harnyx_commons.sandbox.options import BlockIOLimits

    commands = []
    def runner(args, **kwargs):
        commands.append(args[1])
        raise subprocess.CalledProcessError(1, args, stderr="name already in use")

    manager = DockerSandboxManager(command_runner=runner)
    monkeypatch.setattr(manager, "_write_failure_diagnostics", lambda **kwargs: None)
    with pytest.raises(RuntimeError):
        manager._launch_container(SandboxOptions(
            image="image", container_name="existing", pull_policy="never",
            block_io_limits=BlockIOLimits("/owned/node", 32, 4194304),
        ))
    assert commands == ["create"]


@pytest.mark.parametrize("version", ["1.51", "1.54", "1.56"])
def test_block_io_create_preserves_cli_configuration_and_never_updates(monkeypatch, version):
    from harnyx_commons.sandbox.options import BlockIOLimits

    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    calls = []
    config = {"Image": "mutable:tag", "Env": ["TOKEN=synthetic"], "User": "1000:1000",
              "Entrypoint": ["/python"], "Cmd": ["-m", "probe"], "WorkingDir": "/work"}
    host_config = {"ReadonlyRootfs": True, "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"],
                   "Binds": ["owned-volume:/work:rw"], "Memory": 12345, "NetworkMode": "isolated",
                   "Ulimits": [{"Name": "nofile", "Soft": 100, "Hard": 100}],
                   "PortBindings": {"8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8080"}]}}
    def handle(request):
        calls.append(request.method)
        if request.method == "GET":
            assert request.url.path == f"/v{version}/containers/template/json"
            return httpx.Response(200, json={
                "Name": "/consumer", "Image": "sha256:pinned", "State": {"Status": "created"},
                "Config": config, "HostConfig": host_config,
                "NetworkSettings": {"Networks": {"isolated": {
                    "Aliases": ["worker"], "IPAMConfig": {"IPv4Address": "172.20.0.5"},
                    "EndpointID": "obsolete", "NetworkID": "runtime-id", "IPAddress": "", "DNSNames": ["template"],
                }}},
            })
        assert request.url.path == f"/v{version}/containers/create"
        assert request.url.params["name"] == "consumer"
        payload = json.loads(request.content)
        assert payload == {
            **config, "Image": "sha256:pinned", "HostConfig": {
                **host_config,
                **{f"BlkioDevice{direction}{unit}": [{"Path": "/owned/slot.node", "Rate": rate}]
                   for direction in ("Read", "Write")
                   for unit, rate in (("IOps", 32), ("Bps", 4194304))},
            },
            "NetworkingConfig": {"EndpointsConfig": {"isolated": {
                "Aliases": ["worker"], "IPAMConfig": {"IPv4Address": "172.20.0.5"},
            }}},
        }
        assert calls == ["GET", "rm", "POST"]
        return httpx.Response(201, json={"Id": "limited-id", "Warnings": None})

    def runner(args, **kwargs):
        if args[1] == "rm":
            calls.append("rm")
            assert args == ["docker", "rm", "-v", "template"]
        return subprocess_completed(args, version)

    monkeypatch.setattr(docker_module.httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    manager = DockerSandboxManager(command_runner=runner)
    assert manager.recreate_with_block_io("template", BlockIOLimits("/owned/slot.node", 32, 4194304)) == "limited-id"


@pytest.mark.parametrize("failure", ["warning", "timeout", "disconnect", "conflict", "cleanup"])
def test_block_io_failed_recreation_cleans_owned_replacement_or_retains_identity(monkeypatch, failure):
    from harnyx_commons.sandbox.options import BlockIOLimits

    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    removed = []
    def handle(request):
        if request.method == "GET":
            return httpx.Response(200, json={
                "Name": "/consumer", "Image": "sha256:pinned", "State": {"Status": "created"},
                "Config": {}, "HostConfig": {}, "NetworkSettings": {"Networks": {}},
            })
        if failure in ("timeout", "cleanup"):
            raise httpx.ReadTimeout("response lost", request=request)
        if failure == "disconnect":
            raise httpx.ReadError("connection lost", request=request)
        if failure == "conflict":
            return httpx.Response(409, json={"message": "name in use"})
        return httpx.Response(201, json={"Id": "limited-id", "Warnings": ["I/O unsupported"]})

    monkeypatch.setattr(docker_module.httpx, "HTTPTransport", lambda **kwargs: httpx.MockTransport(handle))
    manager = DockerSandboxManager(command_runner=lambda args, **kw: subprocess_completed(args, "1.54"))
    monkeypatch.setattr(manager, "_best_effort_remove", lambda name: removed.append(name) or failure != "cleanup")
    with pytest.raises((RuntimeError, httpx.HTTPError)) as caught:
        manager.recreate_with_block_io("template", BlockIOLimits("/owned/node", 32, 4194304))
    assert removed == ([] if failure == "conflict" else ["consumer"])
    if failure in ("cleanup", "timeout", "disconnect", "conflict"):
        assert isinstance(caught.value, SandboxStartError)
        assert caught.value.unremoved_deployment.identifier == "consumer"


@pytest.mark.parametrize("stage", ["create", "start"])
def test_limited_launch_timeout_retains_cleanup_identity_and_redacts_credentials(monkeypatch, stage):
    from harnyx_commons.sandbox.options import BlockIOLimits

    secret = "test-private-credential"  # noqa: S105 - synthetic redaction fixture
    def runner(args, **kwargs):
        if args[1] == stage:
            raise subprocess.TimeoutExpired(args, 1, stderr=secret.encode())
        return subprocess_completed(args, "created-id" if args[1] == "create" else "")

    manager = DockerSandboxManager(command_runner=runner)
    monkeypatch.setattr(manager, "_write_failure_diagnostics", lambda **kwargs: None)
    monkeypatch.setattr(manager, "recreate_with_block_io", lambda *args: "created-id")
    with pytest.raises(SandboxStartError) as caught:
        manager._launch_container(SandboxOptions(
            image="image", container_name="consumer", pull_policy="never",
            env={"API_KEY": secret}, block_io_limits=BlockIOLimits("/owned/node", 32, 4194304),
        ))
    assert caught.value.unremoved_deployment.identifier == "consumer"
    assert secret not in str(caught.value.__cause__)
    assert secret not in str(caught.value.__cause__.stderr)
    assert secret not in str(caught.value.__cause__.cmd)


def _resource_response(payload: dict[str, object]) -> httpx.Response:
    return httpx.Response(200, json=payload, request=httpx.Request("GET", "http://sandbox.local/resources"))


def test_scoped_leaf_oom_classifier_accounts_isolated_events_and_fails_safe() -> None:
    responses: list[httpx.Response | Exception] = [
        # First isolated leaf OOM: docker_event consumes 1 of 1 -> isolated (False).
        _resource_response({"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 1}),
        # Sticky Docker inspect OOMKilled=true while leaf_oom_count > 0 -> isolated (False).
        _resource_response({"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 1}),
        # Two concurrent leaf OOMs bump leaf_oom_count to 3: two docker_events consume 2 then 3 -> False, False.
        _resource_response({"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 3}),
        _resource_response({"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 3}),
        # Excess/unexplained 4th docker_event while leaf_oom_count stays 3 -> fail safe (True) after retries!
        *[
            _resource_response({"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 3})
            for _ in range(docker_module._DOCKER_OOM_SCOPE_RETRIES)
        ],
    ]
    iterator = iter(responses)

    def fake_get(_url: str, **_kwargs: object) -> httpx.Response:
        item = next(iterator)
        if isinstance(item, Exception):
            raise item
        return item

    classifier = docker_module._ScopedLeafOOMClassifier(
        base_url="http://sandbox.local",
        control_token="token",  # noqa: S106 - test credential
        http_get=fake_get,
        sleep=lambda _seconds: None,
    )
    assert classifier("docker_event") is False
    assert classifier("docker_inspect") is False
    assert classifier("docker_event") is False
    assert classifier("docker_event") is False
    assert classifier("docker_event") is True


@pytest.mark.parametrize(
    ("source", "reply"),
    [
        (
            "docker_inspect",
            _resource_response(
                {"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 0}
            ),
        ),
        (
            "docker_inspect",
            _resource_response(
                {"counter_status": "ready", "oom_kill_count": 0, "draining": True, "leaf_oom_count": 1}
            ),
        ),
        (
            "docker_inspect",
            _resource_response(
                {"counter_status": "unavailable", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 1}
            ),
        ),
        (
            "docker_event",
            _resource_response(
                {"counter_status": "ready", "oom_kill_count": 1, "draining": False, "leaf_oom_count": 1}
            ),
        ),
        ("docker_event", httpx.ConnectError("supervisor died")),
    ],
)
def test_scoped_leaf_oom_classifier_fails_safe_on_unattributed_or_unavailable_state(
    source: str,
    reply: httpx.Response | Exception,
) -> None:
    def fake_get(_url: str, **_kwargs: object) -> httpx.Response:
        if isinstance(reply, Exception):
            raise reply
        return reply

    classifier = docker_module._ScopedLeafOOMClassifier(
        base_url="http://sandbox.local",
        control_token="token",  # noqa: S106 - test credential
        http_get=fake_get,
        sleep=lambda _seconds: None,
    )
    assert classifier(source) is True  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("image_label", "query_limits"),
    [
        (None, (384, 384, 384)),
        ("v1", (384, 384, 384)),
        ("v1", None),
        ("v99", (384, 384, 384)),
    ],
)
def test_evaluation_image_capability_detection_and_helper_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    image_label: str | None,
    query_limits: tuple[int, ...] | None,
) -> None:
    from harnyx_miner_sdk.sandbox_protocol import (
        EVALUATION_RESOURCE_POLICY_ENV,
        QUERY_CGROUP_ISOLATION_ENV,
        QUERY_CGROUP_ISOLATION_LABEL,
    )

    full_id = "a" * 64
    immutable_image_id = "sha256:" + ("b" * 64)
    commands: list[list[str]] = []

    class FakeEventsProcess:
        def __init__(self) -> None:
            import io

            self.stdout = io.StringIO("")
            self._terminated = False

        def poll(self) -> int | None:
            return 0 if self._terminated else None

        def terminate(self) -> None:
            self._terminated = True

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        commands.append(list(args))
        if args[:3] == ["docker", "image", "inspect"]:
            labels = {} if image_label is None else {QUERY_CGROUP_ISOLATION_LABEL: image_label}
            return subprocess_completed(args, json.dumps({"Id": immutable_image_id, "Config": {"Labels": labels}}))
        if args[:3] == ["docker", "volume", "create"]:
            return subprocess_completed(args, args[-1] + "\n")
        if args[:3] == ["docker", "volume", "rm"]:
            return subprocess_completed(args, args[-1] + "\n")
        if args[:2] == ["docker", "run"] and "-d" in args:
            return subprocess_completed(args, full_id + "\n")
        if args[:2] == ["docker", "run"] and "cat" in args:
            return subprocess_completed(args, f"0::/docker/{full_id}\n")
        if args[:2] == ["docker", "run"] and "harnyx_sandbox.sandbox.cgroup_provision" in args:
            return subprocess_completed(args, "")
        if args[:2] == ["docker", "inspect"] and "{{.State.OOMKilled}}" in args:
            return subprocess_completed(args, "false\n")
        if args[:2] == ["docker", "inspect"]:
            inspect_payload = {"Id": full_id, "State": {"Running": True, "Status": "running"}}
            return subprocess_completed(args, json.dumps(inspect_payload))
        if args[:2] in (["docker", "stop"], ["docker", "rm"]):
            return subprocess_completed(args, "")
        raise AssertionError(f"unexpected command: {args}")

    class ResourceClient(DummyClient):
        def __init__(self, base_url: str, host_container_url: str | None) -> None:
            super().__init__(base_url, host_container_url)
            self.close_observer = None

        def configure_resources(self, observe, close_observer, reconcile=None) -> None:
            del observe, reconcile
            self.close_observer = close_observer

        def close(self) -> None:
            if self.close_observer is not None:
                self.close_observer()
            super().close()

    observed_scope_events: list[object] = []
    orig_obs = docker_module._DockerOOMObservation

    def capture_obs(*args: object, **kwargs: object):
        observed_scope_events.append(kwargs.get("scope_event"))
        return orig_obs(*args, **kwargs)

    monkeypatch.setattr(docker_module, "_DockerOOMObservation", capture_obs)
    monkeypatch.setattr(
        docker_module.httpx,
        "get",
        lambda url, **_kw: _resource_response(
            {"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 0}
        ),
    )

    manager = DockerSandboxManager(
        docker_binary="docker",
        host="127.0.0.1",
        command_runner=runner,
        client_factory=lambda base_url, host_url, _token: ResourceClient(base_url, host_url),
        log_runner=lambda *args, **kwargs: FakeEventsProcess(),
    )
    options = SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name="harnyx-sandbox-test",
        pull_policy="never",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
        env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
        labels={"harnyx.sandbox.managed": "true", "harnyx.sandbox.owner": "validator"},
        query_memory_limits_mib=query_limits,
    )

    if image_label == "v99":
        with pytest.raises(RuntimeError, match="unsupported sandbox query cgroup isolation mode"):
            manager.start(options)
        assert not any(cmd[:2] == ["docker", "run"] for cmd in commands)
        assert not any(cmd[:3] == ["docker", "volume", "create"] for cmd in commands)
        return

    deployment = manager.start(options)
    try:
        run_cmd = next(cmd for cmd in commands if cmd[:2] == ["docker", "run"] and "-d" in cmd)
        if query_limits is None:
            assert run_cmd[-1] == "harnyx/harnyx-subnet-sandbox:testnet"
            assert deployment.gate_volume is None
            assert observed_scope_events == [None]
            assert f"{QUERY_CGROUP_ISOLATION_ENV}=1" not in run_cmd
            assert "--cgroupns" not in run_cmd
            assert not any("cgroup_provision" in " ".join(cmd) for cmd in commands)
        elif image_label is None:
            assert run_cmd[-1] == immutable_image_id
            assert deployment.gate_volume is None
            assert observed_scope_events == [None]
            assert f"{QUERY_CGROUP_ISOLATION_ENV}=1" not in run_cmd
            assert "--cgroupns" not in run_cmd
            assert not any("cgroup_provision" in " ".join(cmd) for cmd in commands)
        else:
            assert run_cmd[-1] == immutable_image_id
            assert deployment.gate_volume == "harnyx-sandbox-test-gate"
            assert isinstance(observed_scope_events[0], docker_module._ScopedLeafOOMClassifier)
            assert f"{QUERY_CGROUP_ISOLATION_ENV}=1" in run_cmd
            assert run_cmd[run_cmd.index("--cgroupns") + 1] == "private"
            assert any("type=volume,src=harnyx-sandbox-test-gate,dst=/gate,volume-nocopy" in arg for arg in run_cmd)
            init_cmd = next(cmd for cmd in commands if "harnyx_sandbox.sandbox.cgroup_provision" in cmd)
            assert init_cmd[init_cmd.index("--user") + 1] == "0"
            assert init_cmd[init_cmd.index("--cap-drop") + 1] == "ALL"
            assert init_cmd[init_cmd.index("--network") + 1] == "none"
            assert "--read-only" in init_cmd
            assert f"type=bind,src=/sys/fs/cgroup/docker/{full_id},dst=/target" in init_cmd
            assert "type=volume,src=harnyx-sandbox-test-gate,dst=/gate,volume-nocopy" in init_cmd
            assert init_cmd[-3:] == ["384", "384", "384"]
            assert immutable_image_id in init_cmd
    finally:
        assert manager.stop(deployment) is True
    if image_label == "v1" and query_limits is not None:
        assert ["docker", "volume", "rm", "harnyx-sandbox-test-gate"] in commands


def test_oom_observation_close_interrupts_scoped_classifier_retries_without_race() -> None:
    import os
    import threading

    stop_event = threading.Event()
    entered_retry = threading.Event()
    attempts = 0

    def fake_get(_url: str, **_kwargs: object) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        entered_retry.set()
        return _resource_response(
            {"counter_status": "ready", "oom_kill_count": 0, "draining": False, "leaf_oom_count": 0}
        )

    class BlockingEventsProcess:
        def __init__(self) -> None:
            self.r_fd, self.w_fd = os.pipe()
            self.stdout = os.fdopen(self.r_fd, "r", encoding="utf-8")
            self._terminated = False
            os.write(self.w_fd, b"oom\n")

        def poll(self) -> int | None:
            return 0 if self._terminated else None

        def terminate(self) -> None:
            if not self._terminated:
                self._terminated = True
                os.close(self.w_fd)

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    classifier = docker_module._ScopedLeafOOMClassifier(
        base_url="http://sandbox.local",
        control_token="token",  # noqa: S106 - test credential
        http_get=fake_get,
        stop_event=stop_event,
    )
    obs = docker_module._DockerOOMObservation(
        "docker",
        "cid",
        lambda *args, **kwargs: subprocess_completed(args[0], "false\n"),
        lambda *args, **kwargs: BlockingEventsProcess(),  # type: ignore[arg-type,return-value]
        scope_event=classifier,
        stop_event=stop_event,
    )
    assert entered_retry.wait(2.0)
    obs.close()
    assert stop_event.is_set()
    assert attempts < docker_module._DOCKER_OOM_SCOPE_RETRIES


def test_launch_failure_with_unconfirmed_gate_volume_removal_raises_sandbox_start_error() -> None:
    from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV, QUERY_CGROUP_ISOLATION_LABEL

    immutable_image_id = "sha256:" + ("c" * 64)

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        if args[:3] == ["docker", "image", "inspect"]:
            return subprocess_completed(
                args,
                json.dumps({"Id": immutable_image_id, "Config": {"Labels": {QUERY_CGROUP_ISOLATION_LABEL: "v1"}}}),
            )
        if args[:3] == ["docker", "volume", "create"]:
            return subprocess_completed(args, "harnyx-sandbox-fail-gate\n")
        if args[:2] == ["docker", "run"]:
            raise subprocess.CalledProcessError(125, args, stderr="cgroupns rejected")
        if args[:3] == ["docker", "volume", "rm"]:
            raise subprocess.CalledProcessError(1, args, stderr="volume busy")
        if args[:3] == ["docker", "volume", "ls"]:
            return subprocess_completed(args, "harnyx-sandbox-fail-gate\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    options = SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name="harnyx-sandbox-fail",
        pull_policy="never",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
        env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
        query_memory_limits_mib=(384, 384, 384),
    )
    with pytest.raises(SandboxStartError) as exc_info:
        manager.start(options)
    assert exc_info.value.unremoved_deployment.gate_volume == "harnyx-sandbox-fail-gate"


def test_cgroup_provision_failure_raises_setup_error_after_confirmed_cleanup() -> None:
    from harnyx_commons.sandbox.docker import CgroupIsolationSetupError
    from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV, QUERY_CGROUP_ISOLATION_LABEL

    full_id = "d" * 64
    immutable_image_id = "sha256:" + ("e" * 64)
    commands: list[list[str]] = []

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        commands.append(list(args))
        if args[:3] == ["docker", "image", "inspect"]:
            return subprocess_completed(
                args,
                json.dumps({"Id": immutable_image_id, "Config": {"Labels": {QUERY_CGROUP_ISOLATION_LABEL: "v1"}}}),
            )
        if args[:3] == ["docker", "volume", "create"]:
            return subprocess_completed(args, args[-1] + "\n")
        if args[:2] == ["docker", "run"] and "-d" in args:
            return subprocess_completed(args, full_id + "\n")
        if args[:2] == ["docker", "inspect"]:
            return subprocess_completed(
                args,
                json.dumps({"Id": full_id, "State": {"Running": True, "Status": "running"}}),
            )
        if args[:2] == ["docker", "run"] and "cat" in args:
            return subprocess_completed(args, f"0::/docker/{full_id}\n")
        if args[:2] == ["docker", "run"] and "harnyx_sandbox.sandbox.cgroup_provision" in args:
            raise subprocess.CalledProcessError(1, args, stderr="memory.swap.max not found")
        if args[:2] in (["docker", "stop"], ["docker", "rm"], ["docker", "logs"]):
            return subprocess_completed(args, "")
        if args[:3] == ["docker", "volume", "rm"]:
            return subprocess_completed(args, args[-1] + "\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    options = SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name="harnyx-sandbox-init-fail",
        pull_policy="never",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
        env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
        query_memory_limits_mib=(384, 384, 384),
    )
    with pytest.raises(CgroupIsolationSetupError) as exc_info:
        manager.start(options)
    assert exc_info.value.stage == "cgroup_init"
    assert ["docker", "volume", "rm", "harnyx-sandbox-init-fail-gate"] in commands


def test_cleanup_stale_gate_volumes_intersects_owner_labels() -> None:
    commands: list[list[str]] = []
    removed = False

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        nonlocal removed
        del kwargs
        commands.append(list(args))
        if args[:3] == ["docker", "volume", "ls"]:
            if removed:
                return subprocess_completed(args, "")
            if "label=harnyx.sandbox.gate=true" in args:
                return subprocess_completed(args, "vol-a\nvol-other\n")
            return subprocess_completed(args, "vol-a\n")
        if args == ["docker", "volume", "rm", "vol-a"]:
            removed = True
            return subprocess_completed(args, "vol-a\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", command_runner=runner)
    assert manager.cleanup_stale_gate_volumes(labels={"harnyx.sandbox.owner": "validator"}) is True
    assert ["docker", "volume", "rm", "vol-a"] in commands


def test_gate_volume_create_failure_cleans_up_before_raising_setup_error() -> None:
    from harnyx_commons.sandbox.docker import CgroupIsolationSetupError
    from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV, QUERY_CGROUP_ISOLATION_LABEL

    immutable_image_id = "sha256:" + ("f" * 64)
    commands: list[list[str]] = []

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        commands.append(list(args))
        if args[:3] == ["docker", "image", "inspect"]:
            return subprocess_completed(
                args,
                json.dumps({"Id": immutable_image_id, "Config": {"Labels": {QUERY_CGROUP_ISOLATION_LABEL: "v1"}}}),
            )
        if args[:3] == ["docker", "volume", "create"]:
            raise subprocess.TimeoutExpired(args, timeout=120.0)
        if args[:3] == ["docker", "volume", "rm"]:
            return subprocess_completed(args, "harnyx-sandbox-vol-timeout-gate\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    options = SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name="harnyx-sandbox-vol-timeout",
        pull_policy="never",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
        env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
        query_memory_limits_mib=(384, 384, 384),
    )
    with pytest.raises(CgroupIsolationSetupError) as exc_info:
        manager.start(options)
    assert exc_info.value.stage == "gate_volume_create"
    assert ["docker", "volume", "rm", "harnyx-sandbox-vol-timeout-gate"] in commands


def test_gate_volume_create_failure_with_unconfirmed_cleanup_raises_sandbox_start_error() -> None:
    from harnyx_miner_sdk.sandbox_protocol import EVALUATION_RESOURCE_POLICY_ENV, QUERY_CGROUP_ISOLATION_LABEL

    immutable_image_id = "sha256:" + ("1" * 64)

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        if args[:3] == ["docker", "image", "inspect"]:
            return subprocess_completed(
                args,
                json.dumps({"Id": immutable_image_id, "Config": {"Labels": {QUERY_CGROUP_ISOLATION_LABEL: "v1"}}}),
            )
        if args[:3] == ["docker", "volume", "create"]:
            raise subprocess.TimeoutExpired(args, timeout=120.0)
        if args[:3] == ["docker", "volume", "rm"]:
            raise subprocess.CalledProcessError(1, args, stderr="daemon unavailable")
        if args[:3] == ["docker", "volume", "ls"]:
            return subprocess_completed(args, "harnyx-sandbox-vol-leak-gate\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    options = SandboxOptions(
        image="harnyx/harnyx-subnet-sandbox:testnet",
        container_name="harnyx-sandbox-vol-leak",
        pull_policy="never",
        host_port=9000,
        host_container_url=_HOST_CONTAINER_URL,
        env={EVALUATION_RESOURCE_POLICY_ENV: "1"},
        query_memory_limits_mib=(384, 384, 384),
    )
    with pytest.raises(SandboxStartError) as exc_info:
        manager.start(options)
    assert exc_info.value.unremoved_deployment.gate_volume == "harnyx-sandbox-vol-leak-gate"


def test_prune_dangling_images_removes_only_unreferenced_same_repo_dangling_images() -> None:
    current_id = "sha256:" + ("a" * 64)
    removable_id = "sha256:" + ("b" * 64)
    in_use_id = "sha256:" + ("c" * 64)
    tagged_id = "sha256:" + ("d" * 64)
    unrelated_id = "sha256:" + ("e" * 64)
    repo = "harnyx/harnyx-subnet-sandbox"
    rm_commands: list[list[str]] = []

    image_metadata = {
        f"{repo}@sha256:{'1' * 64}": {
            "Id": current_id,
            "RepoTags": [],
            "RepoDigests": [f"{repo}@sha256:{'1' * 64}"],
        },
        removable_id: {
            "Id": removable_id,
            "RepoTags": [],
            "RepoDigests": [f"{repo}@sha256:{'2' * 64}"],
        },
        in_use_id: {
            "Id": in_use_id,
            "RepoTags": [],
            "RepoDigests": [f"{repo}@sha256:{'3' * 64}"],
        },
        tagged_id: {
            "Id": tagged_id,
            "RepoTags": [f"{repo}:pinned-backup"],
            "RepoDigests": [f"{repo}@sha256:{'4' * 64}"],
        },
        unrelated_id: {
            "Id": unrelated_id,
            "RepoTags": [],
            "RepoDigests": [f"postgres@sha256:{'5' * 64}"],
        },
    }

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        if args == ["docker", "image", "inspect", "--format", "{{json .}}", f"{repo}@sha256:{'1' * 64}"]:
            return subprocess_completed(args, json.dumps(image_metadata[args[-1]]))
        if args == ["docker", "images", "--filter", "dangling=true", "--no-trunc", "-q"]:
            return subprocess_completed(args, "\n".join([current_id, in_use_id, removable_id, tagged_id, unrelated_id]))
        if args[:5] == ["docker", "image", "inspect", "--format", "{{json .}}"]:
            lines = [json.dumps(image_metadata[image_id]) for image_id in args[5:] if image_id in image_metadata]
            return subprocess_completed(args, "\n".join(lines))
        if args[:3] == ["docker", "image", "rm"]:
            rm_commands.append(args)
            if args[-1] == in_use_id:
                raise subprocess.CalledProcessError(1, args, stderr="image is being used by running container")
            return subprocess_completed(args, f"Deleted: {args[-1]}\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    removed = manager.prune_dangling_images(current_image=f"{repo}@sha256:{'1' * 64}")

    assert removed == (removable_id,)
    assert rm_commands == [
        ["docker", "image", "rm", in_use_id],
        ["docker", "image", "rm", removable_id],
    ]
    assert all("-f" not in cmd and "--force" not in cmd for cmd in rm_commands)


def test_prune_dangling_images_prunes_extra_candidate_without_repo_digests() -> None:
    current_id = "sha256:" + ("1" * 64)
    previous_dangling_id = "sha256:" + ("2" * 64)
    previous_tagged_id = "sha256:" + ("3" * 64)
    rm_commands: list[list[str]] = []

    image_metadata = {
        current_id: {"Id": current_id, "RepoTags": ["harnyx-validator:local"], "RepoDigests": []},
        previous_dangling_id: {"Id": previous_dangling_id, "RepoTags": [], "RepoDigests": []},
        previous_tagged_id: {"Id": previous_tagged_id, "RepoTags": ["harnyx-validator:keep"], "RepoDigests": []},
    }

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        if args == ["docker", "image", "inspect", "--format", "{{json .}}", current_id]:
            return subprocess_completed(args, json.dumps(image_metadata[current_id]))
        if args == ["docker", "images", "--filter", "dangling=true", "--no-trunc", "-q"]:
            return subprocess_completed(args, "")
        if args[:5] == ["docker", "image", "inspect", "--format", "{{json .}}"]:
            lines = [json.dumps(image_metadata[image_id]) for image_id in args[5:] if image_id in image_metadata]
            return subprocess_completed(args, "\n".join(lines))
        if args[:3] == ["docker", "image", "rm"]:
            rm_commands.append(args)
            return subprocess_completed(args, f"Deleted: {args[-1]}\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    removed = manager.prune_dangling_images(
        current_image=current_id,
        extra_candidate_ids=(previous_dangling_id, previous_tagged_id),
    )

    assert removed == (previous_dangling_id,)
    assert rm_commands == [["docker", "image", "rm", previous_dangling_id]]


def test_prune_dangling_images_skips_candidates_with_malformed_repo_tags() -> None:
    current_id = "sha256:" + ("a" * 64)
    malformed_id = "sha256:" + ("b" * 64)
    valid_id = "sha256:" + ("c" * 64)
    repo = "harnyx/harnyx-subnet-sandbox"
    rm_commands: list[list[str]] = []

    image_metadata = {
        current_id: {"Id": current_id, "RepoTags": [f"{repo}:finney"], "RepoDigests": [f"{repo}@sha256:{'1' * 64}"]},
        malformed_id: {"Id": malformed_id, "RepoTags": "not-a-list", "RepoDigests": [f"{repo}@sha256:{'2' * 64}"]},
        valid_id: {"Id": valid_id, "RepoTags": [], "RepoDigests": [f"{repo}@sha256:{'3' * 64}"]},
    }

    def runner(args: list[str], **kwargs: object) -> CompletedProcess[str]:
        del kwargs
        if args == ["docker", "image", "inspect", "--format", "{{json .}}", current_id]:
            return subprocess_completed(args, json.dumps(image_metadata[current_id]))
        if args == ["docker", "images", "--filter", "dangling=true", "--no-trunc", "-q"]:
            return subprocess_completed(args, "\n".join([malformed_id, valid_id]))
        if args[:5] == ["docker", "image", "inspect", "--format", "{{json .}}"]:
            lines = [json.dumps(image_metadata[image_id]) for image_id in args[5:] if image_id in image_metadata]
            return subprocess_completed(args, "\n".join(lines))
        if args[:3] == ["docker", "image", "rm"]:
            rm_commands.append(args)
            return subprocess_completed(args, f"Deleted: {args[-1]}\n")
        raise AssertionError(f"unexpected command: {args}")

    manager = DockerSandboxManager(docker_binary="docker", host="127.0.0.1", command_runner=runner)
    removed = manager.prune_dangling_images(current_image=current_id)

    assert removed == (valid_id,)
    assert rm_commands == [["docker", "image", "rm", valid_id]]


