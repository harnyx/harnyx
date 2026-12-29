from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import bittensor as bt
import httpx
import pytest

from harnyx_commons.bittensor import build_canonical_request
from harnyx_commons.domain.miner_task import (
    EvaluationDetails,
    EvaluationError,
    FastScoreEvidence,
    FastScoreExpectedComponent,
    Response,
    ScoreBreakdown,
)
from harnyx_commons.domain.session import Session, SessionStatus
from harnyx_commons.domain.tool_call import ToolCall, ToolCallDetails, ToolCallOutcome
from harnyx_commons.errors import BudgetExceededError, ToolInvocationTimeoutError, ToolProviderError
from harnyx_validator.application.dto.evaluation import (
    MinerTaskAttemptAuditRecord,
    MinerTaskAttemptRetryDecision,
    MinerTaskAttemptStatus,
    MinerTaskAttemptTerminalEffect,
    MinerTaskRunSubmission,
    PlatformOwnedTaskExecution,
    PlatformOwnedTaskResult,
    SandboxFailureDiagnostics,
    TokenUsageSummary,
    ValidatorBatchFailureDetail,
)
from harnyx_validator.application.ports.platform import (
    PlatformTaskAttemptIdentity,
    PlatformToolProxyGrantExhaustedError,
    PlatformWeightsUnavailableError,
)
from harnyx_validator.domain.evaluation import MinerTaskRun
from harnyx_validator.infrastructure.tools.platform_client import (
    AsyncPlatformToolProxyPlatformClient,
    HttpPlatformClient,
    PlatformClientError,
    PlatformToolProxyBudgetExceededError,
    PlatformToolProxyInterruptedError,
    PlatformToolProxyInvocationError,
    PlatformToolProxyProviderError,
    PlatformToolProxyToolTimeoutError,
)

_HEADER_PATTERN = re.compile(r'^Bittensor\s+ss58="(?P<ss58>[^"]+)",\s*sig="(?P<sig>[0-9a-f]+)"$')
_ASSIGNMENT_TOKEN = "assignment-token"  # noqa: S105 - fixed test-only assignment token


def _keypair() -> bt.Keypair:
    return bt.Keypair.create_from_mnemonic(bt.Keypair.generate_mnemonic())


def _weights_response() -> httpx.Response:
    payload = {
        "weights": {"42": 0.7, "7": 0.3},
        "champion_uid": 42,
    }
    return httpx.Response(status_code=200, json=payload)


def _artifact_response(content: bytes) -> httpx.Response:
    return httpx.Response(status_code=200, content=content)


class _FlakyTransport:
    def __init__(
        self,
        *,
        first_exception: type[httpx.TransportError],
        success_response: httpx.Response,
    ) -> None:
        self._first_exception = first_exception
        self._success_response = success_response
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if len(self.requests) == 1:
            raise self._first_exception("timed out", request=request)
        return self._success_response


class _AlwaysFailTransport:
    def __init__(self, *, exceptions: list[httpx.TransportError]) -> None:
        self._exceptions = exceptions
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        raise self._exceptions[len(self.requests) - 1]


def _assert_signed(request: httpx.Request, keypair: bt.Keypair) -> None:
    header = request.headers.get("Authorization")
    assert header is not None
    match = _HEADER_PATTERN.match(header)
    assert match is not None
    assert match.group("ss58") == keypair.ss58_address
    path = request.url.raw_path.decode()
    query = request.url.query
    if query and "?" not in path:
        path = f"{path}?{query}"
    body = request.content or b""
    canonical = build_canonical_request(request.method, path, body)
    signature = bytes.fromhex(match.group("sig"))
    assert keypair.verify(canonical, signature)


def _tool_call(*, session_id, issued_at: datetime) -> ToolCall:
    return ToolCall(
        receipt_id="receipt-1",
        session_id=session_id,
        uid=7,
        tool="search_web",
        issued_at=issued_at,
        outcome=ToolCallOutcome.OK,
        details=ToolCallDetails(
            request_hash="request-hash",
            request_payload={"query": "smoke"},
            response_hash="response-hash",
            response_payload={"ok": True},
        ),
    )


def test_get_champion_weights_returns_weights() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        if request.method == "GET" and request.url.path == "/v1/weights":
            return _weights_response()
        return httpx.Response(status_code=404)

    keypair = _keypair()
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    weights = client.get_champion_weights()

    assert weights.weights == {42: 0.7, 7: 0.3}
    assert weights.champion_uid == 42


def test_get_champion_weights_maps_weights_unavailable_response() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        _assert_signed(request, keypair)
        if request.method == "GET" and request.url.path == "/v1/weights":
            return httpx.Response(
                status_code=503,
                json={
                    "error_code": "weights_unavailable",
                    "message": "participant emission unavailable",
                },
            )
        return httpx.Response(status_code=404)

    keypair = _keypair()
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformWeightsUnavailableError, match="participant emission unavailable"):
        client.get_champion_weights()

    assert [request.url.path for request in seen_requests] == ["/v1/weights"]


@pytest.mark.anyio("asyncio")
async def test_request_miner_task_work_posts_active_attempts_and_parses_assignments() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    session_id = uuid4()
    seen_body: dict[str, object] | None = None
    seen_timeout: dict[str, float] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body, seen_timeout
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/tasks":
            seen_body = json.loads(request.content)
            seen_timeout = request.extensions.get("timeout")
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-06-22T00:00:00+00:00",
                    "tasks": [
                        {
                            "batch_id": str(batch_id),
                            "artifact": {
                                "uid": 7,
                                "artifact_id": str(artifact_id),
                                "content_hash": "abc",
                                "size_bytes": 1,
                                "miner_hotkey_ss58": "miner-hotkey",
                            },
                            "task": {
                                "task_id": str(task_id),
                                "query": {"text": "smoke"},
                                "budget_usd": 0.05,
                            },
                            "attempt_number": 2,
                            "max_attempts": 3,
                            "assignment_token": _ASSIGNMENT_TOKEN,
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    assignments = await client.request_miner_task_work(
        target_concurrency=4,
        max_active_artifacts=2,
        active_attempts=(
            PlatformTaskAttemptIdentity(
                batch_id=batch_id,
                artifact_id=artifact_id,
                task_id=task_id,
                attempt_number=1,
                validator_session_id=session_id,
            ),
        ),
    )

    assert seen_body == {
        "target_concurrency": 4,
        "max_active_artifacts": 2,
        "active_attempts": [
            {
                "batch_id": str(batch_id),
                "artifact_id": str(artifact_id),
                "task_id": str(task_id),
                "attempt_number": 1,
                "validator_session_id": str(session_id),
            }
        ],
        "worker_instance_id": str(client.work_owner_instance_id),
    }
    assert seen_timeout == {
        "connect": 10.0,
        "read": 300.0,
        "write": 10.0,
        "pool": 10.0,
    }
    assert len(assignments) == 1
    assert assignments[0].artifact.artifact_id == artifact_id
    assert assignments[0].task.task_id == task_id
    assert assignments[0].attempt_number == 2
    assert assignments[0].max_attempts == 3
    assert assignments[0].assignment_token == _ASSIGNMENT_TOKEN


@pytest.mark.anyio("asyncio")
async def test_request_miner_task_work_adopts_owner_generation_once_and_propagates_it() -> None:
    keypair = _keypair()
    seen_bodies: list[dict[str, object]] = []
    responses = [
        {"server_time": "2026-12-04T00:00:00+00:00", "owner_generation": 2, "tasks": []},
        {"server_time": "2026-12-04T00:00:10+00:00", "owner_generation": 3, "tasks": []},
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(status_code=200, json=responses.pop(0))

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    await client.request_miner_task_work(target_concurrency=2, max_active_artifacts=1, active_attempts=())
    assert client.work_owner_generation == 2
    assert "owner_generation" not in seen_bodies[0]
    assert seen_bodies[0]["worker_instance_id"] == str(client.work_owner_instance_id)

    # Subsequent poll sends adopted generation 2 and does NOT hijack generation 3 if fenced.
    await client.request_miner_task_work(target_concurrency=2, max_active_artifacts=1, active_attempts=())
    assert seen_bodies[1]["owner_generation"] == 2
    assert client.work_owner_generation == 2


async def test_request_miner_task_work_defers_boot_registration_when_register_owner_is_false() -> None:
    keypair = _keypair()
    seen_bodies: list[dict[str, object]] = []
    responses = [
        {"server_time": "2026-12-04T00:00:00+00:00", "owner_generation": 1, "tasks": []},
        {"server_time": "2026-12-04T00:00:10+00:00", "owner_generation": 2, "tasks": []},
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        seen_bodies.append(json.loads(request.content))
        return httpx.Response(status_code=200, json=responses.pop(0))

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    # Heartbeat during startup disk recovery omits worker_instance_id and does NOT adopt generation 1.
    await client.request_miner_task_work(
        target_concurrency=1,
        max_active_artifacts=1,
        active_attempts=(),
        register_owner=False,
    )
    assert "worker_instance_id" not in seen_bodies[0]
    assert "owner_generation" not in seen_bodies[0]
    assert client.work_owner_generation is None

    # Once recovery finishes, register_owner=True registers worker_instance_id and adopts generation 2.
    await client.request_miner_task_work(
        target_concurrency=2,
        max_active_artifacts=1,
        active_attempts=(),
        register_owner=True,
    )
    assert seen_bodies[1]["worker_instance_id"] == str(client.work_owner_instance_id)
    assert "owner_generation" not in seen_bodies[1]
    assert client.work_owner_generation == 2


async def test_request_miner_task_work_cancels_http_request() -> None:
    keypair = _keypair()
    request_started = asyncio.Event()
    request_cancelled = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        assert request.method == "POST"
        assert request.url.path == "/v2/miner-task-work/tasks"
        request_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            request_cancelled.set()
            raise

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    task = asyncio.create_task(
        client.request_miner_task_work(
            target_concurrency=1,
            max_active_artifacts=1,
            active_attempts=(),
        )
    )
    await asyncio.wait_for(request_started.wait(), timeout=1.0)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await asyncio.wait_for(request_cancelled.wait(), timeout=1.0)


def test_submit_miner_task_work_results_posts_audit_only_retry_attempt() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    session_id = uuid4()
    started_at = datetime(2026, 6, 22, 0, 0, tzinfo=UTC)
    seen_body: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/results":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-06-22T00:00:02+00:00",
                    "results": [
                        {
                            "batch_id": str(batch_id),
                            "artifact_id": str(artifact_id),
                            "task_id": str(task_id),
                            "attempt_number": 1,
                            "outcome": "accepted",
                            "canonical": False,
                            "reason_code": None,
                            "reason": None,
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    acknowledgements = client.submit_miner_task_work_results(
        (
            PlatformOwnedTaskResult(
                batch_id=batch_id,
                artifact_id=artifact_id,
                task_id=task_id,
                attempt_number=1,
                result=None,
                terminal_attempt=MinerTaskAttemptAuditRecord(
                    validator_session_id=session_id,
                    batch_id=batch_id,
                    artifact_id=artifact_id,
                    task_id=task_id,
                    attempt_number=1,
                    uid=7,
                    miner_hotkey_ss58="miner-hotkey",
                    started_at=started_at,
                    finished_at=started_at + timedelta(seconds=1),
                    status=MinerTaskAttemptStatus.FAILED,
                    error_code="timeout_miner_owned",
                    error_summary_code="timeout_miner_owned",
                    retry_decision=MinerTaskAttemptRetryDecision.WILL_RETRY,
                    terminal_effect=None,
                    max_attempts=2,
                    execution_log=(_tool_call(session_id=session_id, issued_at=started_at),),
                ),
            ),
        )
    )

    assert seen_body is not None
    item = seen_body["results"][0]  # type: ignore[index]
    assert item["result"] is None
    assert item["terminal_attempt"]["validator_session_id"] == str(session_id)
    assert item["terminal_attempt"]["retry_decision"] == "will_retry"
    assert item["terminal_attempt"]["terminal_effect"] is None
    assert "execution_log" not in item["terminal_attempt"]
    assert acknowledgements[0].outcome == "accepted"
    assert acknowledgements[0].canonical is False
    assert acknowledgements[0].reason_code is None


def test_submit_miner_task_work_results_posts_delivery_failure_detail() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    session_id = uuid4()
    started_at = datetime(2026, 6, 22, 0, 0, tzinfo=UTC)
    seen_body: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/results":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-06-22T00:00:02+00:00",
                    "results": [
                        {
                            "batch_id": str(batch_id),
                            "artifact_id": str(artifact_id),
                            "task_id": str(task_id),
                            "attempt_number": 1,
                            "outcome": "accepted",
                            "canonical": True,
                            "reason_code": None,
                            "reason": None,
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )
    client.submit_miner_task_work_results(
        (
            PlatformOwnedTaskResult(
                batch_id=batch_id,
                artifact_id=artifact_id,
                task_id=task_id,
                attempt_number=1,
                result=None,
                terminal_attempt=MinerTaskAttemptAuditRecord(
                    validator_session_id=session_id,
                    batch_id=batch_id,
                    artifact_id=artifact_id,
                    task_id=task_id,
                    attempt_number=1,
                    uid=7,
                    miner_hotkey_ss58="miner-hotkey",
                    started_at=started_at,
                    finished_at=started_at + timedelta(seconds=1),
                    status=MinerTaskAttemptStatus.FAILED,
                    error_code="sandbox_start_failed",
                    error_summary_code="sandbox_start_failed",
                    retry_decision=MinerTaskAttemptRetryDecision.WILL_NOT_RETRY,
                    terminal_effect=MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE,
                    max_attempts=1,
                    delivery_failure_detail=ValidatorBatchFailureDetail(
                        error_code="sandbox_start_failed",
                        error_message="sandbox start failed",
                        occurred_at=started_at,
                        artifact_id=artifact_id,
                        task_id=task_id,
                        uid=7,
                        sandbox_diagnostics=SandboxFailureDiagnostics(
                            exit_code=255,
                            docker_inspect_error_tail="command=docker inspect stderr=No such container",
                            docker_logs_error_tail="command=docker logs stderr=daemon unavailable",
                        ),
                    ),
                ),
            ),
        )
    )

    assert seen_body is not None
    attempt = seen_body["results"][0]["terminal_attempt"]  # type: ignore[index]
    assert attempt["delivery_failure_detail"]["error_message"] == "sandbox start failed"
    assert attempt["delivery_failure_detail"]["sandbox_diagnostics"]["exit_code"] == 255
    assert attempt["delivery_failure_detail"]["sandbox_diagnostics"]["docker_inspect_error_tail"] == (
        "command=docker inspect stderr=No such container"
    )
    assert attempt["delivery_failure_detail"]["sandbox_diagnostics"]["docker_logs_error_tail"] == (
        "command=docker logs stderr=daemon unavailable"
    )


@pytest.mark.parametrize(("include_fast_evidence", "rejected"), [(False, False), (True, False), (False, True)])
def test_submit_miner_task_work_results_serializes_score_evidence_contract(
    include_fast_evidence: bool,
    rejected: bool,
) -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    session_id = uuid4()
    started_at = datetime(2026, 6, 22, 0, 0, tzinfo=UTC)
    seen_body: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/results":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-06-22T00:00:02+00:00",
                    "results": [
                        {
                            "batch_id": str(batch_id),
                            "artifact_id": str(artifact_id),
                            "task_id": str(task_id),
                            "attempt_number": 1,
                            "outcome": "accepted",
                            "canonical": True,
                            "reason_code": None,
                            "reason": None,
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )
    session = Session(
        session_id=session_id,
        uid=7,
        task_id=task_id,
        issued_at=started_at,
        expires_at=started_at + timedelta(minutes=5),
        budget_usd=0.05,
        status=SessionStatus.COMPLETED,
    )
    result = PlatformOwnedTaskResult(
        batch_id=batch_id,
        artifact_id=artifact_id,
        task_id=task_id,
        attempt_number=1,
        result=MinerTaskRunSubmission(
            batch_id=batch_id,
            run=MinerTaskRun(
                session_id=session_id,
                uid=7,
                artifact_id=artifact_id,
                task_id=task_id,
                response=Response(text="answer"),
                details=EvaluationDetails(
                    score_breakdown=ScoreBreakdown(
                        comparison_score=1.0,
                        total_score=1.0,
                        scoring_version=("deepsearchqa-f1-v1" if include_fast_evidence else "v1"),
                        fast_score_evidence=(
                            FastScoreEvidence(
                                expected_components=(
                                    FastScoreExpectedComponent(
                                        component_id="answer",
                                        is_correct=True,
                                    ),
                                ),
                                excessive_components=(),
                                precision=1.0,
                                recall=1.0,
                            )
                            if include_fast_evidence
                            else None
                        ),
                    ),
                ),
                completed_at=started_at + timedelta(seconds=1),
            ),
            score=1.0,
            execution_log=(_tool_call(session_id=session_id, issued_at=started_at),),
            usage=TokenUsageSummary.empty(),
            session=session,
        ),
        terminal_attempt=MinerTaskAttemptAuditRecord(
            validator_session_id=session_id,
            batch_id=batch_id,
            artifact_id=artifact_id,
            task_id=task_id,
            attempt_number=1,
            uid=7,
            miner_hotkey_ss58="miner-hotkey",
            started_at=started_at,
            finished_at=started_at + timedelta(seconds=1),
            status=MinerTaskAttemptStatus.SUCCEEDED,
            error_code=None,
            error_summary_code=None,
            retry_decision=MinerTaskAttemptRetryDecision.WILL_NOT_RETRY,
            terminal_effect=MinerTaskAttemptTerminalEffect.TASK_RESULT,
            max_attempts=1,
            execution_log=(),
        ),
    )

    capture = json.dumps({"text": "x" * (1024 * 1024 + 1), "value": "雪\x00\ud800\\u0000"})
    if rejected:
        assert result.result is not None
        run = result.result.run.model_copy(
            update={
                "response": None,
                "rejected_response": capture,
                "details": EvaluationDetails(error=EvaluationError(code="miner_response_invalid", message="too long")),
            }
        )
        result = result.model_copy(update={"result": result.result.model_copy(update={"run": run, "score": 0.0})})
    acknowledgements = client.submit_miner_task_work_results((result,))

    assert seen_body is not None
    item = seen_body["results"][0]  # type: ignore[index]
    assert "validator" not in item["result"]
    assert "execution_log" not in item["result"]
    assert "execution_log" not in item["terminal_attempt"]
    if rejected:
        assert item["result"]["run"]["rejected_response"] == capture
        assert item["result"]["run"]["response"] is None
        assert item["result"]["score"] == 0
        return
    assert "rejected_response" not in item["result"]["run"]
    breakdown = item["result"]["specifics"]["score_breakdown"]
    if include_fast_evidence:
        assert breakdown["fast_score_evidence"] == {
            "expected_components": [{"component_id": "answer", "is_correct": True}],
            "excessive_components": [],
            "precision": 1.0,
            "recall": 1.0,
        }
    else:
        assert "fast_score_evidence" not in breakdown
    assert acknowledgements[0].outcome == "accepted"
    assert acknowledgements[0].canonical is True


def test_submit_miner_task_work_executions_does_not_send_platform_owned_attempt_budget() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    session_id = uuid4()
    started_at = datetime(2026, 6, 22, 0, 0, tzinfo=UTC)
    seen_body: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/executions":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-06-22T00:00:02+00:00",
                    "executions": [
                        {
                            "batch_id": str(batch_id),
                            "artifact_id": str(artifact_id),
                            "task_id": str(task_id),
                            "attempt_number": 1,
                            "outcome": "accepted",
                            "canonical": True,
                            "reason_code": None,
                            "reason": None,
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )
    session = Session(
        session_id=session_id,
        uid=7,
        task_id=task_id,
        issued_at=started_at,
        expires_at=started_at + timedelta(minutes=5),
        budget_usd=0.05,
        status=SessionStatus.COMPLETED,
    )

    acknowledgements = client.submit_miner_task_work_executions(
        (
            PlatformOwnedTaskExecution(
                batch_id=batch_id,
                artifact_id=artifact_id,
                task_id=task_id,
                attempt_number=1,
                max_attempts=2,
                validator_session_id=session_id,
                uid=7,
                miner_hotkey_ss58="miner-hotkey",
                started_at=started_at,
                execution_completed_at=started_at + timedelta(seconds=1),
                response=Response(text="answer"),
                session=session,
                usage=TokenUsageSummary.empty(),
                execution_log=(_tool_call(session_id=session_id, issued_at=started_at),),
                trace=None,
            ),
        )
    )

    assert seen_body is not None
    item = seen_body["executions"][0]  # type: ignore[index]
    assert "max_attempts" not in item
    assert item["response"]["text"] == "answer"
    assert item["session"]["status"] == "completed"
    assert "execution_log" not in item
    assert acknowledgements[0].outcome == "accepted"
    assert acknowledgements[0].canonical is True


def test_request_scoreable_miner_task_work_executions_posts_limit() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    validator_session_id = uuid4()
    seen_body: dict[str, object] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/scoreable-executions":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={"server_time": "2026-07-07T00:00:00+00:00", "executions": []},
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    executions = client.request_scoreable_miner_task_work_executions(
        limit=3,
        active_scoring=(
            PlatformTaskAttemptIdentity(
                batch_id=batch_id,
                artifact_id=artifact_id,
                task_id=task_id,
                attempt_number=2,
                validator_session_id=validator_session_id,
            ),
        ),
    )

    assert executions == ()
    assert seen_body == {
        "limit": 3,
        "active_scoring": [
            {
                "batch_id": str(batch_id),
                "artifact_id": str(artifact_id),
                "task_id": str(task_id),
                "attempt_number": 2,
                "validator_session_id": str(validator_session_id),
            }
        ],
    }


def test_request_scoreable_miner_task_work_executions_parses_wire_payload() -> None:
    keypair = _keypair()
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    validator_session_id = uuid4()
    started_at = datetime(2026, 7, 7, 0, 0, tzinfo=UTC)
    completed_at = started_at + timedelta(seconds=2)

    def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        if request.method == "POST" and request.url.path == "/v2/miner-task-work/scoreable-executions":
            return httpx.Response(
                status_code=200,
                json={
                    "server_time": "2026-07-07T00:00:00+00:00",
                    "executions": [
                        {
                            "batch_id": str(batch_id),
                            "artifact": {
                                "uid": 7,
                                "artifact_id": str(artifact_id),
                                "content_hash": "artifact-hash",
                                "size_bytes": 123,
                                "miner_hotkey_ss58": "miner-hotkey",
                            },
                            "task": {
                                "task_id": str(task_id),
                                "query": {"text": "question"},
                                "reference_answer": {"text": "reference"},
                                "budget_usd": 0.05,
                            },
                            "attempt_number": 1,
                            "max_attempts": 2,
                            "validator_session_id": str(validator_session_id),
                            "uid": 7,
                            "miner_hotkey_ss58": "miner-hotkey",
                            "started_at": started_at.isoformat(),
                            "execution_completed_at": completed_at.isoformat(),
                            "response": {"text": "answer"},
                            "session": {
                                "session_id": str(validator_session_id),
                                "uid": 7,
                                "status": "completed",
                                "issued_at": started_at.isoformat(),
                                "expires_at": (started_at + timedelta(minutes=5)).isoformat(),
                            },
                            "usage": {
                                "total_prompt_tokens": 5,
                                "total_completion_tokens": 7,
                                "total_tokens": 12,
                                "call_count": 1,
                                "by_provider": {
                                    "chutes": {
                                        "model-a": {
                                            "prompt_tokens": 5,
                                            "completion_tokens": 7,
                                            "total_tokens": 12,
                                            "call_count": 1,
                                        }
                                    }
                                },
                            },
                            "total_tool_usage": {
                                "search_tool": {
                                    "call_count": 1,
                                    "cost": 0.01,
                                    "reference_cost": 0.01,
                                },
                                "search_tool_cost": 0.01,
                                "llm": {
                                    "call_count": 1,
                                    "prompt_tokens": 5,
                                    "completion_tokens": 7,
                                    "total_tokens": 12,
                                    "reasoning_tokens": 0,
                                    "cost": 0.02,
                                    "reference_cost": 0.02,
                                    "providers": {
                                        "chutes": {
                                            "model-a": {
                                                "usage": {
                                                    "prompt_tokens": 5,
                                                    "completion_tokens": 7,
                                                    "total_tokens": 12,
                                                    "call_count": 1,
                                                },
                                                "cost": 0.02,
                                                "reference_cost": 0.02,
                                            }
                                        }
                                    },
                                },
                                "llm_cost": 0.02,
                                "reference_total_cost_usd": 0.03,
                                "reference_cost_by_provider": {"chutes": 0.03},
                            },
                            "execution_log": [
                                {
                                    "receipt_id": "receipt-1",
                                    "session_id": str(validator_session_id),
                                    "uid": 7,
                                    "tool": "search_web",
                                    "issued_at": started_at.isoformat(),
                                    "outcome": "ok",
                                    "details": {
                                        "request_hash": "request-hash",
                                        "request_payload": {"query": "smoke"},
                                        "response_hash": "response-hash",
                                        "response_payload": {"ok": True},
                                    },
                                }
                            ],
                            "trace": {
                                "entrypoint_invocation_ms": 1.0,
                                "scoring_judge_selected_routes": ["primary"],
                                "scoring_judge_attempt_count": 1,
                                "scoring_judge_retry_count": 0,
                                "scoring_judge_retry_reasons": [],
                                "scoring_judge_status": "ok",
                            },
                        }
                    ],
                },
            )
        return httpx.Response(status_code=404)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    executions = client.request_scoreable_miner_task_work_executions(limit=1, active_scoring=())

    assert len(executions) == 1
    execution = executions[0]
    assert execution.batch_id == batch_id
    assert execution.artifact_id == artifact_id
    assert execution.task_id == task_id
    assert execution.artifact is not None
    assert execution.artifact.artifact_id == artifact_id
    assert execution.task is not None
    assert execution.task.task_id == task_id
    assert execution.validator_session_id == validator_session_id
    assert execution.started_at == started_at
    assert execution.execution_completed_at == completed_at
    assert execution.response == Response(text="answer")
    assert execution.session.session_id == validator_session_id
    assert execution.session.budget_usd == 0.05
    assert execution.usage.by_provider["chutes"]["model-a"].total_tokens == 12
    assert execution.total_tool_usage.search_tool.call_count == 1
    assert execution.total_tool_usage.llm.providers["chutes"]["model-a"].usage.total_tokens == 12
    assert execution.execution_log == ()
    assert execution.trace is not None
    assert execution.trace.scoring_judge_selected_routes == ("primary",)


async def test_platform_tool_proxy_grant_posts_attempt_number() -> None:
    batch_id = uuid4()
    artifact_id = uuid4()
    task_id = uuid4()
    validator_session_id = uuid4()

    async def handler(request: httpx.Request) -> httpx.Response:
        _assert_signed(request, keypair)
        assert request.method == "POST"
        assert request.url.path == "/v1/platform-tool-proxy/grants"
        assert json.loads(request.content) == {
            "batch_id": str(batch_id),
            "artifact_id": str(artifact_id),
            "task_id": str(task_id),
            "validator_session_id": str(validator_session_id),
            "attempt_number": 2,
            "assignment_token": _ASSIGNMENT_TOKEN,
        }
        return httpx.Response(
            status_code=200,
            json={"token": "platform-tool-proxy-token", "expires_at": "2026-05-30T12:15:00+00:00"},
        )

    keypair = _keypair()
    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    grant = await client.create_platform_tool_proxy_grant(
        batch_id=batch_id,
        artifact_id=artifact_id,
        task_id=task_id,
        validator_session_id=validator_session_id,
        attempt_number=2,
        assignment_token=_ASSIGNMENT_TOKEN,
    )

    assert grant.token == "platform-tool-proxy-token"  # noqa: S105 - fixed test-only proxy token


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda req: httpx.ConnectTimeout("grant connect timed out", request=req),
        lambda req: httpx.RemoteProtocolError("Server disconnected without sending a response.", request=req),
        lambda req: httpx.ReadError("grant read failed", request=req),
        lambda req: httpx.WriteError("grant write failed", request=req),
        lambda req: httpx.ReadTimeout("grant read timed out", request=req),
        lambda req: httpx.PoolTimeout("grant pool timed out", request=req),
    ],
    ids=[
        "connect_timeout",
        "remote_protocol_error",
        "read_error",
        "write_error",
        "read_timeout",
        "pool_timeout",
    ],
)
async def test_platform_tool_proxy_grant_retries_transient_http_error_then_succeeds(
    exc_factory: Callable[[httpx.Request], httpx.HTTPError],
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            raise exc_factory(request)
        return httpx.Response(
            status_code=200,
            json={"token": "platform-tool-proxy-token", "expires_at": "2026-05-30T12:15:00+00:00"},
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(0.0,),
    )

    grant = await client.create_platform_tool_proxy_grant(
        batch_id=uuid4(),
        artifact_id=uuid4(),
        task_id=uuid4(),
        validator_session_id=uuid4(),
        attempt_number=1,
        assignment_token=_ASSIGNMENT_TOKEN,
    )

    assert grant.token == "platform-tool-proxy-token"  # noqa: S105 - fixed test-only proxy token
    assert [request.url.path for request in requests] == [
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
    ]


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_grant_does_not_retry_connect_error() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed", request=request)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(0.0, 0.0),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "platform_tool_proxy_grant_failed"
    assert len(requests) == 1


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_client_expires_idle_keepalive_connections_after_two_seconds() -> None:
    accepted_connections = 0
    response_body = json.dumps(
        {"token": "platform-tool-proxy-token", "expires_at": "2026-05-30T12:15:00+00:00"}
    ).encode("utf-8")
    raw_response = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Connection: keep-alive\r\n"
        + f"Content-Length: {len(response_body)}\r\n\r\n".encode("ascii")
        + response_body
    )

    async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal accepted_connections
        accepted_connections += 1
        try:
            while True:
                header_block = await reader.readuntil(b"\r\n\r\n")
                content_length = 0
                for line in header_block.decode("iso-8859-1").split("\r\n")[1:]:
                    if line.lower().startswith("content-length:"):
                        content_length = int(line.split(":", 1)[1].strip())
                if content_length:
                    await reader.readexactly(content_length)
                writer.write(raw_response)
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = AsyncPlatformToolProxyPlatformClient(
        base_url=f"http://127.0.0.1:{port}",
        hotkey=_keypair(),
        grant_retry_delays_seconds=(),
    )
    try:
        grant_kwargs = {
            "batch_id": uuid4(),
            "artifact_id": uuid4(),
            "task_id": uuid4(),
            "validator_session_id": uuid4(),
            "attempt_number": 1,
            "assignment_token": _ASSIGNMENT_TOKEN,
        }
        await client.create_platform_tool_proxy_grant(**grant_kwargs)
        await client.create_platform_tool_proxy_grant(**grant_kwargs)
        assert accepted_connections == 1

        await asyncio.sleep(2.1)

        await client.create_platform_tool_proxy_grant(**grant_kwargs)
        assert accepted_connections == 2
    finally:
        await client.aclose()
        server.close()
        await server.wait_closed()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "status_code",
    [
        429,
    ],
)
async def test_platform_tool_proxy_grant_retries_transient_status_then_succeeds(status_code: int) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(status_code=status_code, json={"error_code": "temporary_platform_error"})
        return httpx.Response(
            status_code=200,
            json={"token": "platform-tool-proxy-token", "expires_at": "2026-05-30T12:15:00+00:00"},
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(0.0,),
    )

    grant = await client.create_platform_tool_proxy_grant(
        batch_id=uuid4(),
        artifact_id=uuid4(),
        task_id=uuid4(),
        validator_session_id=uuid4(),
        attempt_number=1,
        assignment_token=_ASSIGNMENT_TOKEN,
    )

    assert grant.token == "platform-tool-proxy-token"  # noqa: S105 - fixed test-only proxy token
    assert [request.url.path for request in requests] == [
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
    ]


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_grant_retry_exhaustion_maps_to_grant_failed() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        raise httpx.ConnectTimeout("grant connect timed out", request=request)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(0.0, 0.0),
    )

    with pytest.raises(PlatformToolProxyGrantExhaustedError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "platform_tool_proxy_grant_failed"
    assert len({request.content for request in requests}) == 1
    assert [request.url.path for request in requests] == [
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
    ]


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_grant_transient_status_retry_exhaustion_maps_to_grant_failed(monkeypatch) -> None:
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status_code=503, json={"error_code": "temporary_platform_error"})

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyGrantExhaustedError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert delays == [0.25, 1.0]
    assert exc_info.value.status_code == 503
    assert exc_info.value.error_code == "platform_tool_proxy_grant_failed"
    assert len({request.content for request in requests}) == 1
    assert [request.url.path for request in requests] == [
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
        "/v1/platform-tool-proxy/grants",
    ]


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (403, "platform_tool_proxy_denied", "platform_tool_proxy_denied"),
        (403, "not_a_validator", "platform_tool_proxy_denied"),
        (401, "invalid_signature", "platform_tool_proxy_denied"),
        (403, "forbidden", "platform_tool_proxy_grant_failed"),
        (400, "platform_tool_proxy_grant_failed", "platform_tool_proxy_grant_failed"),
        (503, "platform_tool_proxy_denied", "platform_tool_proxy_denied"),
    ],
)
async def test_platform_tool_proxy_grant_does_not_retry_deterministic_response(status, code, expected) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            status_code=status,
            json={"error_code": code, "message": "grant denied"},
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(0.0, 0.0),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert exc_info.value.error_code == expected
    assert not isinstance(exc_info.value, PlatformToolProxyGrantExhaustedError)
    assert len(requests) == 1


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    ("error_code", "status_code"),
    [
        ("platform_tool_proxy_denied", 403),
        ("platform_tool_proxy_grant_failed", 400),
    ],
)
async def test_platform_tool_proxy_grant_preserves_proxy_error_code(
    error_code: str,
    status_code: int,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/grants":
            return httpx.Response(
                status_code=status_code,
                json={"error_code": error_code, "message": f"{error_code} message"},
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
        grant_retry_delays_seconds=(),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert exc_info.value.status_code == status_code
    assert exc_info.value.error_code == error_code
    assert str(exc_info.value) == f"{error_code} message"


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(status_code=200, text="not json"),
        httpx.Response(status_code=200, json={"token": "grant"}),
    ],
)
async def test_platform_tool_proxy_grant_invalid_success_response_preserves_grant_failed_metadata(
    response: httpx.Response,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/grants":
            return response
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.create_platform_tool_proxy_grant(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            assignment_token=_ASSIGNMENT_TOKEN,
        )

    assert exc_info.value.status_code == 200
    assert exc_info.value.error_code == "platform_tool_proxy_grant_failed"


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_preserves_actual_cost_evidence() -> None:
    seen_body: dict[str, object] | None = None

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_body
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            seen_body = json.loads(request.content)
            return httpx.Response(
                status_code=200,
                json={
                    "response": {"text": "answer"},
                    "execution": {"elapsed_ms": 12.0},
                    "actual_cost_usd": 0.0042,
                    "actual_cost_provider": "openrouter",
                    "actual_cost_evidence": {
                        "settlement_source": "provider_returned",
                        "upstream_provider": "Nebius",
                    },
                },
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    receipt_started_at = datetime(2026, 7, 29, 6, 0, tzinfo=UTC)
    receipt_issued_at = receipt_started_at + timedelta(milliseconds=5)
    result = await client.execute_platform_tool_proxy_tool(
        token="proxy-token",  # noqa: S106 - fixed test-only proxy token
        uid=7,
        artifact_id=uuid4(),
        task_id=uuid4(),
        validator_session_id=uuid4(),
        attempt_number=1,
        receipt_id=str(uuid4()),
        receipt_started_at=receipt_started_at,
        receipt_issued_at=receipt_issued_at,
        tool="llm_chat",
        args=(),
        kwargs={"provider": "openrouter", "model": "openai/gpt-oss-20b", "messages": []},
        transport_timeout_seconds=11.0,
    )

    assert result.actual_cost_evidence == {
        "settlement_source": "provider_returned",
        "upstream_provider": "Nebius",
    }
    assert seen_body is not None
    assert seen_body["receipt_started_at"] == receipt_started_at.isoformat()
    assert seen_body["receipt_issued_at"] == receipt_issued_at.isoformat()


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_maps_tool_timeout_error_code_to_timeout_exception() -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return httpx.Response(
                status_code=408,
                json={"error_code": "tool_timeout", "message": "search_web timed out after 1 second"},
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyToolTimeoutError, match="search_web timed out") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert isinstance(exc_info.value, ToolInvocationTimeoutError)
    assert exc_info.value.status_code == 408
    assert exc_info.value.error_code == "tool_timeout"
    assert requests[0].headers["x-platform-tool-proxy-token"] == "proxy-token"


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_maps_read_timeout_to_tool_timeout() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            raise httpx.ReadTimeout("platform execution timed out", request=request)
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyToolTimeoutError, match="awaiting tool result") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert isinstance(exc_info.value, ToolInvocationTimeoutError)
    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "tool_timeout"


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    ("exception_type", "message"),
    [
        (httpx.RemoteProtocolError, "server disconnected without response"),
    ],
)
async def test_platform_tool_proxy_execute_maps_response_side_interruption_to_platform_interrupted(
    exception_type: type[httpx.HTTPError],
    message: str,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            raise exception_type(message, request=request)
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInterruptedError, match="interrupted before a response") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "platform_interrupted"


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_maps_platform_interrupted_error_code_to_interrupted_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return httpx.Response(
                status_code=503,
                json={
                    "error_code": "platform_interrupted",
                    "message": "platform tool proxy execution interrupted before completion",
                },
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInterruptedError, match="interrupted before completion") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "platform_interrupted"


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    ("exception_type", "message"),
    [
        (httpx.ConnectTimeout, "platform endpoint unavailable"),
    ],
)
async def test_platform_tool_proxy_execute_keeps_pre_response_start_failures_validator_owned(
    exception_type: type[httpx.HTTPError],
    message: str,
) -> None:
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            raise exception_type(message, request=request)
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert exc_info.value.status_code == 0
    assert exc_info.value.error_code == "platform_tool_proxy_execution_failed"
    assert len(requests) == 1


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_maps_provider_failed_to_tool_provider_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return httpx.Response(
                status_code=502,
                json={"error_code": "provider_failed", "message": "provider rejected"},
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyProviderError, match="provider rejected") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert isinstance(exc_info.value, ToolProviderError)
    assert exc_info.value.status_code == 502
    assert exc_info.value.error_code == "provider_failed"


@pytest.mark.anyio("asyncio")
async def test_platform_tool_proxy_execute_maps_budget_exhausted_to_budget_error() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return httpx.Response(
                status_code=400,
                json={"error_code": "budget_exhausted", "message": "grant budget exhausted"},
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyBudgetExceededError, match="grant budget exhausted") as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert isinstance(exc_info.value, BudgetExceededError)
    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == "budget_exhausted"


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "error_code",
    [
        "platform_tool_proxy_denied",
        "platform_error",
    ],
)
async def test_platform_tool_proxy_execute_maps_proxy_policy_errors_to_non_provider_error(
    error_code: str,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return httpx.Response(
                status_code=400,
                json={"error_code": error_code, "message": f"{error_code} message"},
            )
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.error_code == error_code
    assert str(exc_info.value) == f"{error_code} message"


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(status_code=200, text="not json"),
        httpx.Response(status_code=200, json={"execution": {"elapsed_ms": 1.0}}),
    ],
)
async def test_platform_tool_proxy_execute_invalid_success_response_preserves_platform_error_metadata(
    response: httpx.Response,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/platform-tool-proxy/tools/execute":
            return response
        return httpx.Response(status_code=404)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformToolProxyInvocationError) as exc_info:
        await client.execute_platform_tool_proxy_tool(
            token="proxy-token",  # noqa: S106 - fixed test-only proxy token
            uid=7,
            artifact_id=uuid4(),
            task_id=uuid4(),
            validator_session_id=uuid4(),
            attempt_number=1,
            receipt_id=str(uuid4()),
            tool="search_web",
            args=(),
            kwargs={"provider": "parallel", "search_queries": ["harnyx"]},
            transport_timeout_seconds=11.0,
        )

    assert exc_info.value.status_code == 200
    assert exc_info.value.error_code == "platform_error"


def test_get_champion_weights_retries_transient_connect_timeout() -> None:
    keypair = _keypair()
    transport = _FlakyTransport(
        first_exception=httpx.ConnectTimeout,
        success_response=_weights_response(),
    )
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(transport),
    )

    weights = client.get_champion_weights()

    assert weights.weights == {42: 0.7, 7: 0.3}
    assert weights.champion_uid == 42
    assert [request.url.path for request in transport.requests] == [
        "/v1/weights",
        "/v1/weights",
    ]
    for request in transport.requests:
        _assert_signed(request, keypair)


def test_fetch_artifact_uses_extended_read_timeout() -> None:
    batch_id = uuid4()
    artifact_id = uuid4()
    content = b"artifact"
    keypair = _keypair()
    seen_timeout: dict[str, float] | None = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_timeout
        _assert_signed(request, keypair)
        seen_timeout = request.extensions.get("timeout")
        return _artifact_response(content)

    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    fetched = client.fetch_artifact(batch_id, artifact_id)

    assert fetched == content
    assert seen_timeout == {
        "connect": 10.0,
        "read": 60.0,
        "write": 10.0,
        "pool": 10.0,
    }

    larger_client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        timeout_seconds=90.0,
        transport=httpx.MockTransport(handler),
    )

    assert larger_client.fetch_artifact(batch_id, artifact_id) == content
    assert seen_timeout == {
        "connect": 90.0,
        "read": 90.0,
        "write": 90.0,
        "pool": 90.0,
    }


def test_fetch_artifact_retries_transient_connect_timeout() -> None:
    batch_id = uuid4()
    artifact_id = uuid4()
    content = b"artifact"
    keypair = _keypair()
    transport = _FlakyTransport(
        first_exception=httpx.ConnectTimeout,
        success_response=_artifact_response(content),
    )
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(transport),
    )

    fetched = client.fetch_artifact(batch_id, artifact_id)

    expected_path = f"/v1/miner-task-batches/{batch_id}/artifacts/{artifact_id}"
    assert fetched == content
    assert [request.url.path for request in transport.requests] == [
        expected_path,
        expected_path,
    ]
    for request in transport.requests:
        _assert_signed(request, keypair)


def test_get_champion_weights_does_not_retry_non_connect_transport_failure() -> None:
    requests: list[httpx.Request] = []
    read_timeout = httpx.ReadTimeout("read timed out")

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        _assert_signed(request, keypair)
        raise read_timeout

    keypair = _keypair()
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(httpx.ReadTimeout) as exc_info:
        client.get_champion_weights()

    assert exc_info.value is read_timeout
    assert [request.url.path for request in requests] == ["/v1/weights"]


def test_fetch_artifact_does_not_retry_http_status_failure() -> None:
    batch_id = uuid4()
    artifact_id = uuid4()
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        _assert_signed(request, keypair)
        return httpx.Response(status_code=500)

    keypair = _keypair()
    client = HttpPlatformClient(
        base_url="https://mock.local",
        hotkey=keypair,
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(PlatformClientError):
        client.fetch_artifact(batch_id, artifact_id)

    assert [request.url.path for request in requests] == [
        f"/v1/miner-task-batches/{batch_id}/artifacts/{artifact_id}",
    ]


@pytest.mark.anyio("asyncio")
async def test_decision_proxy_error_preserves_charge() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502,
            json={
                "error_code": "provider_failed",
                "message": "bad answer",
                "billing": {
                    "actual_cost_usd": 0.02,
                    "actual_cost_provider": "openrouter",
                    "reference_cost_usd": 0.04,
                    "cost_evidence": {"inference": "attempted"},
                },
            },
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(PlatformToolProxyProviderError) as error:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id=str(uuid4()),
                tool="decision_query",
                args=(),
                kwargs={
                    "provider": "openrouter",
                    "model": "cloudflare/clef-flash",
                    "state": "s",
                    "questions": {"b": {"type": "boolean", "instructions": "?"}},
                },
                transport_timeout_seconds=11.0,
            )
        assert error.value.billing is not None
        assert error.value.billing.actual_cost_usd == 0.02
        assert error.value.billing.actual_cost_provider == "openrouter"
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("actual,reference", [(0.000019, 0.000084), (None, 0.000084), (0.000019, None)])
async def test_reax_failed_billing_keeps_independent_costs_and_native_evidence(actual, reference) -> None:
    """A hosted error must not lose EUR evidence or equate invoice and reference amounts."""
    from harnyx_commons.tools.http_models import ReaxErrorBillingDTO

    evidence = {"settlement_source": "published_usd_usage_rate", "currency": "EUR", "charge_nanos": 1000}
    wire = ReaxErrorBillingDTO(
        actual_cost_usd=actual, reference_cost_usd=reference, reference_cost_unavailable=reference is None,
        cost_evidence=evidence, usage={"input_tokens": 1000, "output_tokens": 0},
    ).model_dump(mode="json", exclude_none=True)
    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(
            lambda _: httpx.Response(502, json={"error_code": "provider_failed", "message": "failed", "billing": wire})
        ),
    )
    try:
        with pytest.raises(PlatformToolProxyProviderError) as caught:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex, uid=7, artifact_id=uuid4(), task_id=uuid4(), validator_session_id=uuid4(),
                attempt_number=1, receipt_id=str(uuid4()), tool="decision_query", args=(), kwargs={},
                transport_timeout_seconds=11.0,
            )
        billing = caught.value.billing
        assert billing.actual_cost_provider == "reax"
        assert billing.actual_cost_usd == actual and billing.reference_cost_usd == reference
        assert billing.reference_cost_unavailable == (reference is None)
        assert billing.provider_usage == evidence and billing.usage.input_tokens == 1000
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("cost", [-1, "0.02", True])
@pytest.mark.parametrize("error_code", ["provider_failed", "invalid_request"])
async def test_decision_proxy_rejects_malformed_billing(cost, error_code) -> None:
    from pydantic import ValidationError

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502,
            json={
                "error_code": error_code,
                "message": "bad answer",
                "billing": {"actual_cost_usd": cost, "actual_cost_provider": "openrouter"},
            },
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(ValidationError):
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id=str(uuid4()),
                tool="decision_query",
                args=(),
                kwargs={},
                transport_timeout_seconds=11.0,
            )
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize(
    "body", ["<html>Bad Gateway</html>", "[]", '{"message":"gateway failed"}', '{"error_code":"budget_exhausted"}']
)
async def test_decision_proxy_unrecognized_error_keeps_typed_http_failure(body) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, content=body)

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(RuntimeError) as caught:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id="r",
                tool="decision_query",
                args=(),
                kwargs={},
                transport_timeout_seconds=11.0,
            )
        error = caught.value
        assert error.status_code == 502
        assert error.error_code == ("budget_exhausted" if "budget_exhausted" in body else "platform_error")
        assert error.billing is None
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("provider", ["deepseek", "octen"])
@pytest.mark.parametrize("tool", ["search_web", "fetch_page"])
@pytest.mark.parametrize("cost", [0.0, 0.01, -1.0, "0", True])
async def test_deepseek_proxy_rejection_preserves_strict_zero_cost(provider, tool, cost):
    from pydantic import ValidationError

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                502,
                json={
                    "error_code": "provider_failed",
                    "message": "rejected",
                    "billing": {"actual_cost_usd": cost, "actual_cost_provider": provider},
                },
            )
        ),
    )
    try:
        expected_error = PlatformToolProxyProviderError if type(cost) is float and cost == 0 else ValidationError
        with pytest.raises(expected_error) as error:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id=str(uuid4()),
                tool=tool,
                args=(),
                kwargs={"provider": provider},
                transport_timeout_seconds=11.0,
            )
        if expected_error is PlatformToolProxyProviderError:
            assert error.value.billing.actual_cost_usd == 0.0
            assert error.value.billing.actual_cost_provider == provider
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("cost", [0.001, 0.0, -0.001, "0.001", True])
async def test_epochal_fetch_proxy_rejection_preserves_non_negative_billed_cost(cost):
    from pydantic import ValidationError

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local",
        hotkey=_keypair(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                502,
                json={
                    "error_code": "provider_failed",
                    "message": "rejected",
                    "billing": {"actual_cost_usd": cost, "actual_cost_provider": "epochal"},
                },
            )
        ),
    )
    try:
        expected_error = PlatformToolProxyProviderError if type(cost) is float and cost >= 0 else ValidationError
        with pytest.raises(expected_error) as error:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id=str(uuid4()),
                tool="fetch_page",
                args=(),
                kwargs={"provider": "epochal"},
                transport_timeout_seconds=11.0,
            )
        if expected_error is PlatformToolProxyProviderError:
            assert error.value.billing.actual_cost_usd == cost
            assert error.value.billing.actual_cost_provider == "epochal"
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("reference,actual", [(0.008, 0.004), (None, 0.004), (None, None)])
@pytest.mark.parametrize("usage_in_evidence", [False, True])
async def test_openrouter_chat_failure_transports_reference_and_observed_charge(
    reference: float | None, actual: float | None, usage_in_evidence: bool
) -> None:
    usage = {
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 19,
        "reasoning_tokens": 4,
        "prompt_cached_tokens": 2,
    }

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            502,
            json={
                "error_code": "provider_failed",
                "message": "unpriceable or rejected",
                "billing": {
                    "actual_cost_usd": actual,
                    "actual_cost_provider": "openrouter",
                    "reference_cost_usd": reference,
                    "reference_cost_unavailable": reference is None,
                    "cost_evidence": {
                        "maximum_discount": 0.5,
                        "inference": "attempted",
                        **({"token_usage": usage} if usage_in_evidence else {}),
                    },
                    **({} if usage_in_evidence else {"llm_usage": usage}),
                },
            },
        )

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(handler)
    )
    try:
        with pytest.raises(PlatformToolProxyProviderError) as caught:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex,
                uid=7,
                artifact_id=uuid4(),
                task_id=uuid4(),
                validator_session_id=uuid4(),
                attempt_number=1,
                receipt_id=str(uuid4()),
                tool="llm_chat",
                args=(),
                kwargs={"provider": "openrouter", "model": "inception/mercury-3"},
                transport_timeout_seconds=11.0,
            )
        assert caught.value.billing.reference_cost_usd == reference
        assert caught.value.billing.reference_cost_unavailable is (reference is None)
        assert caught.value.billing.actual_cost_usd == actual
        assert caught.value.billing.llm_usage.total_tokens == 19
        assert caught.value.billing.llm_usage.reasoning_tokens == 4
        assert caught.value.billing.llm_usage.prompt_cached_tokens == 2
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("provider,tool", [("cloudflare", "llm_chat"), ("cloudflare", "decision_query"),
                                          ("jev", "decision_query")])
@pytest.mark.parametrize("actual", [0.0, 0.000023])
async def test_published_rate_failures_keep_equal_costs_and_native_usage(
    provider: str, tool: str, actual: float,
) -> None:
    """Rejection/charged-error DTOs must reach Validator error accounting intact."""
    from harnyx_commons.tools.http_models import CloudflareErrorBillingDTO, JevErrorBillingDTO
    usage = {"prompt_tokens": 100, "completion_tokens": 6, "reasoning_tokens": 4, "total_tokens": 110}
    dto = JevErrorBillingDTO if provider == "jev" else CloudflareErrorBillingDTO
    wire = dto.model_validate({
        "actual_cost_provider": provider, "actual_cost_usd": actual, "reference_cost_usd": actual,
        "llm_usage": usage if tool == "llm_chat" and actual else None,
        "usage": {"input_tokens": 100, "output_tokens": 0} if tool == "decision_query" and actual else None,
        "cost_evidence": {"settlement_source": "static_pricing"} if actual else None,
    }).model_dump(mode="json", exclude_none=True)
    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(
            lambda _: httpx.Response(502, json={"error_code": "provider_failed", "message": "failed", "billing": wire})
        ),
    )
    try:
        with pytest.raises(PlatformToolProxyProviderError) as caught:
            await client.execute_platform_tool_proxy_tool(
                token=uuid4().hex, uid=7, artifact_id=uuid4(), task_id=uuid4(), validator_session_id=uuid4(),
                attempt_number=1, receipt_id=str(uuid4()), tool=tool, args=(), kwargs={},
                transport_timeout_seconds=11.0,
            )
        billing = caught.value.billing
        assert billing.actual_cost_provider == provider
        assert billing.actual_cost_usd == billing.reference_cost_usd == actual
        if actual:
            if tool == "llm_chat":
                assert billing.llm_usage.total_tokens == 110
                assert billing.llm_usage.reasoning_tokens == 4
            else:
                assert billing.usage.input_tokens == 100
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("source,successful", [
    ("usage_pricing", True), ("usage_pricing", False), ("timeout_zero", False),
])
async def test_private_proxy_decoder_preserves_unobserved_actual_and_reference_source(source, successful):
    """Compatible validators must decode estimates and timeout policy without inventing provider billing."""
    reference = 0.0 if source == "timeout_zero" else 0.003
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    evidence = {"inference": "unresolved" if source == "timeout_zero" else "attempted",
                "reference_cost_source": source, "token_usage": usage}

    async def handler(request):
        if successful:
            return httpx.Response(200, json={
                "response": {"usage": usage}, "actual_cost_usd": None, "actual_cost_provider": "openrouter",
                "reference_cost_usd": reference, "actual_cost_evidence": evidence,
            })
        return httpx.Response(504 if source == "timeout_zero" else 502, json={
            "error_code": "tool_timeout" if source == "timeout_zero" else "provider_failed", "message": "failed",
            "billing": {"actual_cost_usd": None, "actual_cost_provider": "openrouter",
                        "reference_cost_usd": reference, "reference_cost_unavailable": False,
                        "cost_evidence": evidence},
        })

    client = AsyncPlatformToolProxyPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(handler),
    )
    try:
        request = dict(token=uuid4().hex, uid=7, artifact_id=uuid4(), task_id=uuid4(), validator_session_id=uuid4(),
                       attempt_number=1, receipt_id=str(uuid4()), tool="llm_chat", args=(),
                       kwargs={"provider": "openrouter", "model": "openai/gpt-oss-20b"}, transport_timeout_seconds=11.0)
        if successful:
            result = await client.execute_platform_tool_proxy_tool(**request)
            assert result.actual_cost_usd is None
            assert result.reference_cost_usd == reference
            assert result.actual_cost_evidence["reference_cost_source"] == source
        else:
            with pytest.raises(PlatformToolProxyToolTimeoutError if source == "timeout_zero"
                               else PlatformToolProxyProviderError) as caught:
                await client.execute_platform_tool_proxy_tool(**request)
            assert caught.value.billing.actual_cost_usd is None
            assert caught.value.billing.reference_cost_usd == reference
            assert caught.value.billing.provider_usage["reference_cost_source"] == source
            assert caught.value.billing.llm_usage.total_tokens == 15
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
async def test_image_upload_relay_preserves_grant_metadata_bytes_and_deadline():
    from harnyx_commons.protocol_headers import PLATFORM_TOOL_PROXY_TOKEN_HEADER
    from harnyx_miner_sdk.tools.image_models import IMAGE_UPLOAD_HEADER, ImageUploadRequest

    data, image_id = b"original image bytes", uuid4()
    metadata = ImageUploadRequest.from_bytes(data, uuid4())
    deadline = datetime.now(UTC) + timedelta(seconds=30)
    token = str(uuid4())

    async def handler(request):
        assert request.url.path == "/v1/platform-tool-proxy/tools/images"
        assert request.headers[PLATFORM_TOOL_PROXY_TOKEN_HEADER] == token
        assert ImageUploadRequest.model_validate_json(request.headers[IMAGE_UPLOAD_HEADER]) == metadata
        assert datetime.fromisoformat(request.headers["x-harnyx-upload-deadline"]) == deadline
        assert await request.aread() == data
        return httpx.Response(200, json={"image_id": str(image_id), "mime_type": "image/png",
                                        "size_bytes": len(data)})

    async def body():
        yield data[:4]
        yield data[4:]

    client = AsyncPlatformToolProxyPlatformClient("http://platform", _keypair(), transport=httpx.MockTransport(handler))
    try:
        result = await client.upload_attempt_image(token=token, request=metadata, body=body(), deadline=deadline)
        assert result.image_id == image_id
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("failure", ["invalid", "short", "long", "denied", "server", "network", "response"])
async def test_image_upload_relay_separates_rejection_from_server_failure(failure):
    from harnyx_miner_sdk.tools.image_models import ImageUploadRequest
    from harnyx_validator.application.ports.platform import PlatformImageUploadRejectedError

    async def handler(request):
        await request.aread()
        if failure == "network":
            raise httpx.ConnectError("private downstream address", request=request)
        status = {"invalid": 400, "denied": 403, "server": 503}.get(failure, 200)
        return httpx.Response(status, json={"detail": "private downstream address"})

    async def body():
        yield {"short": b"im", "long": b"too-long"}.get(failure, b"image")

    expected = (
        PlatformImageUploadRejectedError if failure in {"invalid", "short", "long"}
        else PermissionError if failure == "denied" else RuntimeError
    )
    client = AsyncPlatformToolProxyPlatformClient("http://platform", _keypair(), transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(expected) as caught:
            await client.upload_attempt_image(
                token=str(uuid4()), request=ImageUploadRequest.from_bytes(b"image", uuid4()),
                body=body(), deadline=datetime.now(UTC) + timedelta(seconds=30),
            )
        assert "private downstream address" not in str(caught.value)
    finally:
        await client.aclose()


@pytest.mark.anyio("asyncio")
@pytest.mark.parametrize("case", ["complete", "truncated", "first_waiter_cancelled"])
async def test_manifest_is_loaded_once_when_inputs_are_prepared_together(case: str) -> None:
    batch_id, task_id = uuid4(), uuid4()
    reads = 0
    reading = asyncio.Event()
    resume = asyncio.Event()
    files = [
        {"filename": str(i), "size_bytes": 0, "sha256": "a" * 64, "download_url": "https://s3.example/object"}
        for i in range(129)
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal reads
        if request.method == "GET":
            reads += 1
            assert request.url.path == f"/v2/miner-task-work/input-manifests/{task_id}"
            assert request.headers["Authorization"] == "Bearer scoped-token"
            reading.set()
            if case == "first_waiter_cancelled":
                await resume.wait()
            records = files if case == "truncated" else [*files, {"count": len(files)}]
            return httpx.Response(200, content="\n".join(map(json.dumps, records)))
        tasks = [
            {"batch_id": str(batch_id), "artifact": {"uid": i, "artifact_id": str(uuid4()),
             "content_hash": "abc", "size_bytes": 1}, "task": {"task_id": str(task_id), "query": {"text": "Q"}},
             "attempt_number": 1, "max_attempts": 1, "assignment_token": _ASSIGNMENT_TOKEN,
             "input_manifest_grant": "scoped-token"}
            for i in range(10)
        ]
        return httpx.Response(200, json={"tasks": tasks})

    client = HttpPlatformClient(
        base_url="https://mock.local", hotkey=_keypair(), transport=httpx.MockTransport(handler)
    )
    assignments = await client.request_miner_task_work(
        target_concurrency=10, max_active_artifacts=10, active_attempts=()
    )
    assert reads == 0
    loaders = [item.load_inputs for item in assignments if item.load_inputs is not None]
    assert len(loaders) == 10
    if case == "first_waiter_cancelled":
        waiting = [asyncio.create_task(load()) for load in loaders]
        await reading.wait()
        waiting[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting[0]
        resume.set()
        assert all(len(manifest) == 129 for manifest in await asyncio.gather(*waiting[1:]))
    elif case == "truncated":
        errors = await asyncio.gather(*(load() for load in loaders), return_exceptions=True)
        assert all(isinstance(error, PlatformClientError) for error in errors)
    else:
        manifests = await asyncio.gather(*(load() for load in loaders))
        assert len(manifests[0]) == 129
        assert all(files is manifests[0] for files in manifests)
    assert reads == 1
