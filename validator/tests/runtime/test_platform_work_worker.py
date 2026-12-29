from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from threading import Event as ThreadEvent
from uuid import UUID, uuid4

import pytest

from harnyx_commons.domain.miner_task import (
    EvaluationDetails,
    MinerTask,
    Query,
    ReferenceAnswer,
    Response,
    ScoreBreakdown,
)
from harnyx_commons.domain.session import Session, SessionStatus
from harnyx_commons.domain.tool_usage import ToolUsageSummary
from harnyx_validator.application.dto.evaluation import (
    MinerTaskAttemptAuditRecord,
    MinerTaskAttemptRetryDecision,
    MinerTaskAttemptStatus,
    MinerTaskAttemptTerminalEffect,
    MinerTaskRunSubmission,
    MinerTaskWorkAssignment,
    PlatformOwnedTaskExecution,
    PlatformOwnedTaskResult,
    ScriptArtifactSpec,
    TokenUsageSummary,
)
from harnyx_validator.application.ports.platform import (
    PlatformTaskAttemptIdentity,
    PlatformTaskResultAcknowledgement,
)
from harnyx_validator.domain.evaluation import MinerTaskRun
from harnyx_validator.runtime import platform_work_worker as platform_work_worker_module
from harnyx_validator.runtime.platform_work_worker import (
    PlatformWorkWorker,
    ScoringExecutor,
    ScoringSlotConfig,
    ScoringSlotConfigEntry,
    _AssignedArtifactGroup,
    _AssignmentState,
)

pytestmark = pytest.mark.anyio("asyncio")
_ASSIGNMENT_TOKEN_PREFIX = "assignment-token"  # noqa: S105 - fixed test-only assignment token prefix
_MODEL_A = "model-a"
_MODEL_B = "model-b"


class _MonotonicClock:
    def __init__(self) -> None:
        self.current = 0.0

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> None:
        self.current += seconds


async def _run_once_and_consume_platform_work(worker: PlatformWorkWorker) -> None:
    await worker.run_once()
    await _wait_for_work_request_done(worker)
    await worker.run_once()


async def _wait_for_work_request_done(worker: PlatformWorkWorker) -> None:
    for _ in range(100):
        task = worker._work_request_task
        if task is None or task.done():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("platform work request did not finish")


async def _wait_for_scoreable_request_done(worker: PlatformWorkWorker) -> None:
    for _ in range(100):
        task = worker._scoreable_execution_request_task
        if task is None or task.done():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("platform scoreable execution request did not finish")


def _single_model_scoring_config(*, model: str = _MODEL_A, slot_limit: int = 20) -> ScoringSlotConfig:
    return ScoringSlotConfig(entries=(ScoringSlotConfigEntry(model=model, slot_limit=slot_limit),))


def test_scoring_slot_config_entry_normalizes_fallback_models() -> None:
    entry = ScoringSlotConfigEntry(model=" primary ", slot_limit=1, fallback_models=(" fallback ",))

    assert entry.model == "primary"
    assert entry.fallback_models == ("fallback",)


def test_scoring_slot_config_entry_rejects_empty_fallback_model() -> None:
    with pytest.raises(ValueError, match="fallback_models"):
        ScoringSlotConfigEntry(model="primary", slot_limit=1, fallback_models=("",))


def test_scoring_slot_config_entry_rejects_duplicate_fallback_model() -> None:
    with pytest.raises(ValueError, match="fallback_models must be unique"):
        ScoringSlotConfigEntry(model="primary", slot_limit=1, fallback_models=("fallback", "fallback"))


def test_scoring_slot_config_entry_rejects_primary_as_fallback_model() -> None:
    with pytest.raises(ValueError, match="must not include the primary model"):
        ScoringSlotConfigEntry(model="primary", slot_limit=1, fallback_models=("primary",))


def _two_model_scoring_config(
    *,
    first_slot_limit: int = 1,
    second_slot_limit: int = 1,
) -> ScoringSlotConfig:
    return ScoringSlotConfig(
        entries=(
            ScoringSlotConfigEntry(model=_MODEL_A, slot_limit=first_slot_limit),
            ScoringSlotConfigEntry(model=_MODEL_B, slot_limit=second_slot_limit),
        )
    )


def _score_execution_by_model(
    score_execution: ScoringExecutor,
    *,
    model: str = _MODEL_A,
) -> dict[str, ScoringExecutor]:
    return {model: score_execution}


def _active_scoring_record(
    identity: PlatformTaskAttemptIdentity,
    *,
    model: str = _MODEL_A,
) -> platform_work_worker_module._ActiveScoringRecord:
    return platform_work_worker_module._ActiveScoringRecord(identity=identity, model=model)


def _mark_scoring_result_pending_submission(
    worker: PlatformWorkWorker,
    result: PlatformOwnedTaskResult,
    *,
    model: str = _MODEL_A,
) -> None:
    worker._results_pending_submission.append(result)
    worker._scoring_models_for_results_pending_submission[platform_work_worker_module._result_identity(result)] = model


async def test_empty_task_and_scoring_polls_wait_ten_seconds() -> None:
    clock = _MonotonicClock()
    task_polls = []
    scoring_polls = []

    class Platform:
        async def request_miner_task_work(self, **kwargs):
            task_polls.append(clock())
            return ()

        def request_scoreable_miner_task_work_executions(self, **kwargs):
            scoring_polls.append(clock())
            return ()

    async def unexpected_score(execution):
        raise AssertionError("empty poll scheduled scoring")

    worker = PlatformWorkWorker(
        platform=Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        scoring_slot_config=_single_model_scoring_config(),
        score_execution_by_model=_score_execution_by_model(unexpected_score),
        target_concurrency=1,
        max_active_artifacts=1,
        monotonic_clock=clock,
    )
    for elapsed in (0, 1, 8, 1):
        clock.advance(elapsed)
        await worker.run_once()
        await _wait_for_work_request_done(worker)
        await _wait_for_scoreable_request_done(worker)

    assert task_polls == [0, 10]
    assert scoring_polls == [0, 10]


async def test_platform_work_worker_offloads_result_pending_submission(monkeypatch: pytest.MonkeyPatch) -> None:
    """Protect the FastAPI event loop from blocking platform result submission."""

    result = _platform_result()
    observed: dict[str, object] = {}
    to_thread_calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    class _Platform:
        def submit_miner_task_work_results(self, results: tuple[PlatformOwnedTaskResult, ...]):
            observed["submitted_results"] = results
            return (_ack(result),)

        async def request_miner_task_work(self, **kwargs: object) -> tuple[object, ...]:
            observed["request_work_kwargs"] = kwargs
            return ()

    async def fake_to_thread(func, /, *args, **kwargs):
        to_thread_calls.append((func, args, kwargs))
        return func(*args, **kwargs)

    monkeypatch.setattr(platform_work_worker_module.asyncio, "to_thread", fake_to_thread)
    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._results_pending_submission.append(result)

    await worker.run_once()
    await _wait_for_work_request_done(worker)

    submit_func, submit_args, submit_kwargs = to_thread_calls[0]
    assert getattr(submit_func, "__self__", None) is worker._platform
    assert submit_args == ((result,),)
    assert submit_kwargs == {}
    assert len(to_thread_calls) == 1
    assert observed["submitted_results"] == (result,)
    assert observed["request_work_kwargs"] == {
        "target_concurrency": 1,
        "max_active_artifacts": 1,
        "active_attempts": (),
    }
    assert worker._results_pending_submission == []


async def test_platform_work_worker_retains_result_pending_submission_when_report_transport_fails() -> None:
    """Prevent a lost HTTP response from dropping a terminal task result."""

    result = _platform_result()
    work_requests = 0
    scoreable_requests = 0

    class _Platform:
        def submit_miner_task_work_results(self, _results: tuple[PlatformOwnedTaskResult, ...]):
            raise RuntimeError("platform result report failed before acknowledgement")

        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            _ = limit, active_scoring
            nonlocal scoreable_requests
            scoreable_requests += 1
            return ()

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            nonlocal work_requests
            work_requests += 1
            return ()

    async def unexpected_score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        raise AssertionError("worker must not start scoring after result submission fails")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(unexpected_score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._results_pending_submission.append(result)

    await worker.run_once()

    assert worker._results_pending_submission == [result]
    assert worker._work_request_task is None
    assert work_requests == 0
    assert scoreable_requests == 0


async def test_platform_work_worker_scoreable_poll_does_not_block_work_poll() -> None:
    """Slow persisted-execution polling must not block miner task query refill."""

    scoreable_started = ThreadEvent()
    release_scoreable = ThreadEvent()
    work_requests: list[dict[str, object]] = []

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            assert limit == 20
            assert active_scoring == ()
            scoreable_started.set()
            release_scoreable.wait()
            return ()

        async def request_miner_task_work(self, **kwargs: object) -> tuple[object, ...]:
            work_requests.append(kwargs)
            return ()

    async def unexpected_score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        raise AssertionError("no scoreable execution should be returned")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(unexpected_score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    assert await asyncio.to_thread(scoreable_started.wait, 1.0)
    await _wait_for_work_request_done(worker)

    assert work_requests
    assert all(
        request
        == {
            "target_concurrency": 1,
            "max_active_artifacts": 1,
            "active_attempts": (),
        }
        for request in work_requests
    )

    await worker._cancel_scoreable_execution_request_task()
    release_scoreable.set()


async def test_platform_work_worker_scores_persisted_executions_without_consuming_execution_slots() -> None:
    """Scoring persisted execution evidence must not reduce miner task query capacity."""

    batch_id = uuid4()
    artifact = _artifact(uid=7)
    task = _task("scoreable")
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=task)
    final_result = _platform_result(
        _assignment(batch_id=batch_id, artifact=artifact, task=task),
        terminal_effect=MinerTaskAttemptTerminalEffect.TASK_RESULT,
    )
    score_started = asyncio.Event()
    release_score = asyncio.Event()
    submitted: list[tuple[PlatformOwnedTaskResult, ...]] = []
    work_requests: list[dict[str, object]] = []
    scoreable_requests: list[tuple[int, tuple[PlatformTaskAttemptIdentity, ...]]] = []

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            scoreable_requests.append((limit, active_scoring))
            return (execution,) if not active_scoring else ()

        def submit_miner_task_work_results(
            self,
            results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            submitted.append(results)
            return tuple(_ack(item) for item in results)

        async def request_miner_task_work(self, **kwargs: object) -> tuple[object, ...]:
            work_requests.append(kwargs)
            return ()

    async def score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        assert _execution is execution
        score_started.set()
        await release_score.wait()
        return final_result

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await _wait_for_scoreable_request_done(worker)
    await worker.run_once()
    await asyncio.wait_for(score_started.wait(), timeout=1.0)
    await _wait_for_work_request_done(worker)

    scoring_identity = PlatformTaskAttemptIdentity(
        batch_id=execution.batch_id,
        artifact_id=execution.artifact.artifact_id,
        task_id=execution.task_id,
        attempt_number=execution.attempt_number,
        validator_session_id=execution.validator_session_id,
    )
    assert worker._local_inflight_count() == 0
    assert scoreable_requests[0] == (20, ())
    assert all(request == (19, (scoring_identity,)) for request in scoreable_requests[1:])
    assert work_requests
    assert all(
        request
        == {
            "target_concurrency": 1,
            "max_active_artifacts": 1,
            "active_attempts": (),
        }
        for request in work_requests
    )

    release_score.set()
    await asyncio.sleep(0)
    await worker.run_once()

    assert submitted == [(final_result,)]
    assert worker._results_pending_submission == []
    assert worker._scoring_models_for_results_pending_submission == {}


async def test_platform_work_worker_suppresses_stale_scoreable_with_scoring_error_result_pending_submission() -> None:
    """Do not rescore an execution whose scoring error result is already pending submission."""

    batch_id = uuid4()
    artifact = _artifact(uid=9)
    task = _task("stale-scoreable")
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=task)
    result = _platform_result(
        _assignment(batch_id=batch_id, artifact=artifact, task=task),
        terminal_effect=MinerTaskAttemptTerminalEffect.TASK_RESULT,
        successful=True,
        validator_session_id=execution.validator_session_id,
    )
    assert result.result is not None
    result = result.model_copy(
        update={
            "result": result.result.model_copy(update={"run": result.result.run.model_copy(update={"response": None})})
        }
    )
    score_calls = 0

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            assert limit == 20
            assert active_scoring == ()
            return (execution,)

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        nonlocal score_calls
        score_calls += 1
        return result

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await _wait_for_scoreable_request_done(worker)
    _mark_scoring_result_pending_submission(worker, result)
    worker._consume_completed_scoreable_execution_request()

    assert score_calls == 0
    assert worker._active_scoring == {}


async def test_platform_work_worker_requests_only_remaining_scoring_slots() -> None:
    observed_limits: list[int] = []
    observed_active_scoring: list[tuple[PlatformTaskAttemptIdentity, ...]] = []

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            observed_limits.append(limit)
            observed_active_scoring.append(active_scoring)
            return ()

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def never_complete() -> PlatformOwnedTaskResult:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(lambda _execution: never_complete()),
        scoring_slot_config=_single_model_scoring_config(slot_limit=20),
        target_concurrency=1,
        max_active_artifacts=1,
    )
    for _ in range(18):
        task = asyncio.create_task(never_complete())
        worker._active_scoring[task] = _active_scoring_record(
            PlatformTaskAttemptIdentity(
                batch_id=uuid4(),
                artifact_id=uuid4(),
                task_id=uuid4(),
                attempt_number=1,
                validator_session_id=uuid4(),
            )
        )
    _mark_scoring_result_pending_submission(worker, _platform_result(successful=True))

    worker._start_scoreable_execution_request()
    await _wait_for_scoreable_request_done(worker)

    assert observed_limits == [1]
    assert len(observed_active_scoring[0]) == 19
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_does_not_poll_scoreable_executions_when_scoring_full() -> None:
    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            _ = limit, active_scoring
            raise AssertionError("worker must not request scoreable executions when scoring is full")

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def never_complete() -> PlatformOwnedTaskResult:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(lambda _execution: never_complete()),
        scoring_slot_config=_single_model_scoring_config(slot_limit=2),
        target_concurrency=1,
        max_active_artifacts=1,
    )
    for _ in range(2):
        task = asyncio.create_task(never_complete())
        worker._active_scoring[task] = _active_scoring_record(
            PlatformTaskAttemptIdentity(
                batch_id=uuid4(),
                artifact_id=uuid4(),
                task_id=uuid4(),
                attempt_number=1,
                validator_session_id=uuid4(),
            )
        )

    await worker.run_once()

    assert worker._scoreable_execution_request_task is None
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_does_not_start_more_scoring_than_remaining_slots_from_large_response() -> None:
    batch_id = uuid4()
    executions = tuple(
        _platform_execution(batch_id=batch_id, artifact=_artifact(uid=index), task=_task(f"over-return-{index}"))
        for index in range(1, 6)
    )
    score_started: list[UUID] = []
    release_score = asyncio.Event()

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            assert limit == 2
            assert active_scoring == ()
            return executions

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def score_execution(execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        score_started.append(execution.task_id)
        await release_score.wait()
        return _platform_result(
            _assignment(batch_id=execution.batch_id, artifact=execution.artifact, task=execution.task),
            successful=True,
            validator_session_id=execution.validator_session_id,
        )

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(score_execution),
        scoring_slot_config=_single_model_scoring_config(slot_limit=2),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await _wait_for_scoreable_request_done(worker)
    await worker.run_once()
    await asyncio.sleep(0)

    assert len(score_started) == 2
    assert len(worker._active_scoring) == 2
    release_score.set()
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_rotates_scoreable_executions_across_scoring_entries() -> None:
    batch_id = uuid4()
    executions = tuple(
        _platform_execution(batch_id=batch_id, artifact=_artifact(uid=index), task=_task(f"rotate-{index}"))
        for index in range(1, 5)
    )
    started: list[tuple[str, UUID]] = []
    release_score = asyncio.Event()

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            assert limit == 4
            assert active_scoring == ()
            return executions

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    def scoring_executor(model: str) -> ScoringExecutor:
        async def score(execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
            started.append((model, execution.task_id))
            await release_score.wait()
            return _platform_result(
                _assignment(batch_id=execution.batch_id, artifact=execution.artifact, task=execution.task),
                successful=True,
                validator_session_id=execution.validator_session_id,
            )

        return score

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model={
            _MODEL_A: scoring_executor(_MODEL_A),
            _MODEL_B: scoring_executor(_MODEL_B),
        },
        scoring_slot_config=_two_model_scoring_config(first_slot_limit=2, second_slot_limit=2),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await _wait_for_scoreable_request_done(worker)
    await worker.run_once()
    await asyncio.sleep(0)

    assert started == [
        (_MODEL_A, executions[0].task_id),
        (_MODEL_B, executions[1].task_id),
        (_MODEL_A, executions[2].task_id),
        (_MODEL_B, executions[3].task_id),
    ]
    release_score.set()
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_skips_full_scoring_entry_when_assigning_scoreable_executions() -> None:
    batch_id = uuid4()
    executions = tuple(
        _platform_execution(batch_id=batch_id, artifact=_artifact(uid=index), task=_task(f"skip-full-{index}"))
        for index in range(1, 3)
    )
    started_models: list[str] = []
    release_score = asyncio.Event()

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            assert limit == 2
            assert len(active_scoring) == 1
            return executions

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def never_complete() -> PlatformOwnedTaskResult:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def score_with_model_b(execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        started_models.append(_MODEL_B)
        await release_score.wait()
        return _platform_result(
            _assignment(batch_id=execution.batch_id, artifact=execution.artifact, task=execution.task),
            successful=True,
            validator_session_id=execution.validator_session_id,
        )

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model={
            _MODEL_A: lambda _execution: never_complete(),
            _MODEL_B: score_with_model_b,
        },
        scoring_slot_config=_two_model_scoring_config(first_slot_limit=1, second_slot_limit=2),
        target_concurrency=1,
        max_active_artifacts=1,
    )
    active_task = asyncio.create_task(never_complete())
    worker._active_scoring[active_task] = _active_scoring_record(
        PlatformTaskAttemptIdentity(
            batch_id=uuid4(),
            artifact_id=uuid4(),
            task_id=uuid4(),
            attempt_number=1,
            validator_session_id=uuid4(),
        ),
        model=_MODEL_A,
    )

    await worker.run_once()
    await _wait_for_scoreable_request_done(worker)
    await worker.run_once()
    await asyncio.sleep(0)

    assert started_models == [_MODEL_B, _MODEL_B]
    release_score.set()
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_result_pending_submission_consumes_only_assigned_entry_slot() -> None:
    batch_id = uuid4()
    execution = _platform_execution(batch_id=batch_id, artifact=_artifact(uid=1), task=_task("pending-entry-slot"))
    started_models: list[str] = []

    class _Platform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def score_with_model_a(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        raise AssertionError("model A slot is already consumed by the result pending submission")

    async def score_with_model_b(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        started_models.append(_MODEL_B)
        await asyncio.Event().wait()
        raise AssertionError("scoring task should be cancelled by the test")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model={
            _MODEL_A: score_with_model_a,
            _MODEL_B: score_with_model_b,
        },
        scoring_slot_config=_two_model_scoring_config(first_slot_limit=1, second_slot_limit=1),
        target_concurrency=1,
        max_active_artifacts=1,
    )
    _mark_scoring_result_pending_submission(worker, _platform_result(successful=True), model=_MODEL_A)

    assert worker._remaining_scoring_slots() == 1

    worker._start_scoring_executions((execution,))
    await asyncio.sleep(0)

    assert started_models == [_MODEL_B]
    assert tuple(record.model for record in worker._active_scoring.values()) == (_MODEL_B,)
    assert worker._remaining_scoring_slots() == 0
    await worker._cancel_scoring_tasks()


async def test_platform_work_worker_rejects_executor_map_that_does_not_match_config_entries() -> None:
    async def score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        raise AssertionError("constructor should fail before scoring")

    class _Platform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    with pytest.raises(ValueError, match="score_execution_by_model must match"):
        PlatformWorkWorker(
            platform=_Platform(),  # type: ignore[arg-type]
            execute_artifact_assignments=_unexpected_execute_artifact_assignments,
            score_execution_by_model={_MODEL_A: score_execution},
            scoring_slot_config=_two_model_scoring_config(),
            target_concurrency=1,
            max_active_artifacts=1,
        )


async def test_platform_work_worker_submits_results_while_work_poll_is_pending() -> None:
    """Prevent slow assignment polling from blocking terminal result delivery."""

    result = _platform_result()
    poll_started = asyncio.Event()
    release_poll = asyncio.Event()
    submitted: list[tuple[PlatformOwnedTaskResult, ...]] = []

    class _Platform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            poll_started.set()
            await release_poll.wait()
            return ()

        def submit_miner_task_work_results(
            self,
            results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            submitted.append(results)
            return tuple(_ack(item) for item in results)

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await asyncio.wait_for(poll_started.wait(), timeout=1.0)

    worker._results_pending_submission.append(result)
    await worker.run_once()

    assert submitted == [(result,)]
    assert worker._results_pending_submission == []

    release_poll.set()
    await worker._cancel_work_request_task()


async def test_platform_work_worker_cancels_pending_work_poll() -> None:
    """Prevent worker shutdown from waiting on a long Platform work-poll read."""

    poll_started = asyncio.Event()
    poll_cancelled = asyncio.Event()

    class _Platform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            poll_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                poll_cancelled.set()
                raise

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    await asyncio.wait_for(poll_started.wait(), timeout=1.0)

    await worker._cancel_work_request_task()

    assert poll_cancelled.is_set()
    assert worker._work_request_task is None


async def test_platform_work_worker_cancels_pending_scoreable_poll() -> None:
    """Prevent worker shutdown from retaining a long scoreable-execution poll task."""

    poll_started = ThreadEvent()
    release_poll = ThreadEvent()

    class _Platform:
        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            _ = limit, active_scoring
            poll_started.set()
            release_poll.wait()
            return ()

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def unexpected_score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        raise AssertionError("no scoreable execution should be returned")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(unexpected_score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
    )

    await worker.run_once()
    assert await asyncio.to_thread(poll_started.wait, 1.0)

    await worker._cancel_scoreable_execution_request_task()
    release_poll.set()

    assert worker._scoreable_execution_request_task is None


async def test_platform_work_worker_cancels_active_scoring_on_stop() -> None:
    """Stop must not leave persisted-execution scoring tasks running in the background."""

    batch_id = uuid4()
    artifact = _artifact(uid=8)
    task = _task("long-running-score")
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=task)
    scoring_started = asyncio.Event()
    scoring_cancelled = asyncio.Event()

    class _Platform:
        def __init__(self) -> None:
            self.requested = False

        def request_scoreable_miner_task_work_executions(
            self,
            *,
            limit: int,
            active_scoring: tuple[PlatformTaskAttemptIdentity, ...],
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            if active_scoring:
                assert limit == 19
                return ()
            assert limit == 20
            if self.requested:
                return ()
            self.requested = True
            return (execution,)

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            return ()

    async def score_execution(_execution: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        scoring_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            scoring_cancelled.set()
        raise AssertionError("cancelled scoring task should not return a result")

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        score_execution_by_model=_score_execution_by_model(score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=1,
        max_active_artifacts=1,
        poll_interval_seconds=0.01,
    )

    worker.start()
    await asyncio.wait_for(scoring_started.wait(), timeout=1.0)
    await worker.stop()

    assert scoring_cancelled.is_set()
    assert worker._active_scoring == {}


async def test_platform_work_worker_freezes_active_attempts_before_scheduling_work_poll() -> None:
    """Prevent a scheduled work poll from observing a later unreportable starting state."""

    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("scheduled"))
    captured_active_attempts: list[tuple[PlatformTaskAttemptIdentity, ...]] = []

    class _Platform:
        async def request_miner_task_work(
            self,
            *,
            active_attempts: tuple[PlatformTaskAttemptIdentity, ...],
            **_kwargs: object,
        ) -> tuple[object, ...]:
            captured_active_attempts.append(active_attempts)
            return ()

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=2,
        max_active_artifacts=1,
        monotonic_clock=lambda: 0.0,
    )
    group = _assigned_group(artifact_id=artifact.artifact_id)
    assert group.put_nowait(assignment)
    startup_assignment = group.take_nowait_for_startup()
    group.mark_dispatch_ready()
    worker._active_artifacts[(batch_id, artifact.artifact_id)] = group

    await worker.run_once()
    poll_task = worker._work_request_task
    assert poll_task is not None

    claimed = group.claim_initial_for_dispatch(startup_assignment)
    assert claimed is not None
    assert len(group.reportable_identities()) == 1
    await poll_task

    assert captured_active_attempts == [
        (
            PlatformTaskAttemptIdentity(
                batch_id=assignment.batch_id,
                artifact_id=assignment.artifact.artifact_id,
                task_id=assignment.task.task_id,
                attempt_number=assignment.attempt_number,
                validator_session_id=None,
            ),
        )
    ]


async def test_platform_work_worker_removes_acknowledged_rejected_result(caplog: pytest.LogCaptureFixture) -> None:
    """Prevent an explicitly rejected result from blocking future work forever."""

    result = _platform_result()
    observed: dict[str, object] = {}

    class _Platform:
        def submit_miner_task_work_results(
            self,
            _results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            return (
                _ack(
                    result,
                    outcome="rejected",
                    reason_code="conflicting_replay",
                    reason="terminal result conflicts with accepted attempt",
                ),
            )

        async def request_miner_task_work(self, **kwargs: object) -> tuple[object, ...]:
            observed["request_work_kwargs"] = kwargs
            return ()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._results_pending_submission.append(result)

    caplog.set_level(logging.WARNING, logger="harnyx_validator.platform_work_worker")
    await worker.run_once()
    await _wait_for_work_request_done(worker)

    assert worker._results_pending_submission == []
    assert "platform rejected miner task result" in caplog.text
    assert any(record.__dict__.get("reason_code") == "conflicting_replay" for record in caplog.records)
    assert observed["request_work_kwargs"] == {
        "target_concurrency": 1,
        "max_active_artifacts": 1,
        "active_attempts": (),
    }


async def test_worker_groups_assignments_by_artifact_and_reports_all_active_attempts() -> None:
    batch_id = uuid4()
    artifacts = tuple(_artifact(uid=index) for index in range(1, 5))
    assignments = tuple(
        _assignment(batch_id=batch_id, artifact=artifact, task=_task(f"{artifact.uid}-{task_index}"))
        for artifact in artifacts
        for task_index in range(5)
    )

    class _Platform:
        def __init__(self) -> None:
            self.requested = False

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            if self.requested:
                return ()
            self.requested = True
            return assignments

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    async def idle_executor(
        _artifact_id: UUID,
        _assigned_work,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        await close_requested.wait()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=idle_executor,
        target_concurrency=20,
        max_active_artifacts=4,
    )
    await _run_once_and_consume_platform_work(worker)

    assert set(worker._active_artifacts) == {(batch_id, artifact.artifact_id) for artifact in artifacts}
    assert len(worker._active_attempts()) == 20
    for (_batch_id, artifact_id), group in worker._active_artifacts.items():
        assert group.local_inflight_count() == 5
        assert all(
            record.assignment.artifact.artifact_id == artifact_id for record in group.assignment_records.values()
        )

    worker._request_all_artifact_groups_close()
    await worker._cancel_artifact_group_tasks()


async def test_worker_does_not_release_reservations_while_artifact_startup_is_in_flight() -> None:
    clock = _MonotonicClock()
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("never-started"))
    request_active_attempts: list[tuple[PlatformTaskAttemptIdentity, ...]] = []

    class _Platform:
        def __init__(self) -> None:
            self.request_count = 0

        async def request_miner_task_work(
            self,
            *,
            active_attempts: tuple[PlatformTaskAttemptIdentity, ...],
            **_kwargs: object,
        ) -> tuple[MinerTaskWorkAssignment, ...]:
            request_active_attempts.append(active_attempts)
            self.request_count += 1
            return (assignment,) if self.request_count == 1 else ()

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    startup_assignment_seen = asyncio.Event()

    async def slow_startup_executor(
        _artifact_id: UUID,
        assigned_work,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        await assigned_work.take_for_startup()
        startup_assignment_seen.set()
        await close_requested.wait()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=slow_startup_executor,
        target_concurrency=1,
        max_active_artifacts=1,
        dispatch_start_lease_seconds=10.0,
        monotonic_clock=clock,
    )

    await _run_once_and_consume_platform_work(worker)
    await asyncio.wait_for(startup_assignment_seen.wait(), timeout=1.0)
    group = next(iter(worker._active_artifacts.values()))
    record = next(iter(group.assignment_records.values()))
    assert record.state is _AssignmentState.STARTUP_RESERVED
    assert record.dispatchable_at is None
    assert worker._local_inflight_count() == 1

    clock.advance(11.0)
    await _run_once_and_consume_platform_work(worker)

    assert group.task is not None
    assert not group.task.done()
    assert worker._local_inflight_count() == 1
    assert request_active_attempts[-1] == ()
    assert worker._active_attempts() == (
        PlatformTaskAttemptIdentity(
            batch_id=assignment.batch_id,
            artifact_id=assignment.artifact.artifact_id,
            task_id=assignment.task.task_id,
            attempt_number=assignment.attempt_number,
            validator_session_id=None,
        ),
    )

    worker._request_all_artifact_groups_close()
    await worker._cancel_artifact_group_tasks()


async def test_claimed_assignment_failure_before_start_enqueues_result_and_clears_capacity() -> None:
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("start-failed"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    result = _platform_result(
        assignment=assignment,
        terminal_effect=MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE,
    )

    assert group.put_nowait(assignment)
    group.mark_dispatch_ready()
    claimed = group.claim_initial_for_dispatch(assignment)
    assert claimed is not None

    claimed.fail_before_start(result)
    claimed.fail_before_start(result)

    assert group.local_inflight_count() == 0
    assert group.reportable_identities() == ()
    assert group.result_queue.get_nowait() is result
    assert group.result_queue.empty()


async def test_mark_started_does_not_resurrect_released_dispatchable_assignment() -> None:
    clock = _MonotonicClock()
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("released"))
    dispatch_ready = asyncio.Event()

    class _Platform:
        def __init__(self) -> None:
            self.request_count = 0

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            self.request_count += 1
            return (assignment,) if self.request_count == 1 else ()

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    async def queued_executor(
        _artifact_id: UUID,
        assigned_work,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assigned_work.mark_dispatch_ready()
        dispatch_ready.set()
        await close_requested.wait()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=queued_executor,
        target_concurrency=1,
        max_active_artifacts=1,
        dispatch_start_lease_seconds=10.0,
        monotonic_clock=clock,
    )

    await _run_once_and_consume_platform_work(worker)
    await asyncio.wait_for(dispatch_ready.wait(), timeout=1.0)
    group = next(iter(worker._active_artifacts.values()))

    clock.advance(11.0)
    await worker.run_once()

    assert group.claim_initial_for_dispatch(assignment) is None
    assert group.assignment_records == {}

    worker._request_all_artifact_groups_close()
    await worker._cancel_artifact_group_tasks()


async def test_worker_counts_startup_reservations_against_capacity_without_time_expiry() -> None:
    clock = _MonotonicClock()
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("capacity"))

    class _Platform:
        def __init__(self) -> None:
            self.request_count = 0

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            self.request_count += 1
            return (assignment,) if self.request_count == 1 else ()

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    async def never_starting_executor(
        _artifact_id: UUID,
        _assigned_work,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        await close_requested.wait()

    platform = _Platform()
    worker = PlatformWorkWorker(
        platform=platform,  # type: ignore[arg-type]
        execute_artifact_assignments=never_starting_executor,
        target_concurrency=1,
        max_active_artifacts=1,
        dispatch_start_lease_seconds=10.0,
        monotonic_clock=clock,
    )

    await _run_once_and_consume_platform_work(worker)
    await worker.run_once()
    assert platform.request_count == 1

    clock.advance(11.0)
    await _run_once_and_consume_platform_work(worker)

    assert platform.request_count == 1

    worker._request_all_artifact_groups_close()
    await worker._cancel_artifact_group_tasks()


async def test_worker_does_not_poll_platform_when_closing_group_still_consumes_only_artifact_slot() -> None:
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("closing"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    group.state = platform_work_worker_module._ArtifactGroupState.CLOSING
    group.put_nowait(assignment)

    class _Platform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[object, ...]:
            raise AssertionError("worker must not request work while an artifact group is closing")

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._active_artifacts[(batch_id, artifact.artifact_id)] = group

    await worker.run_once()

    assert group.state is platform_work_worker_module._ArtifactGroupState.CLOSING


async def test_worker_polls_platform_when_idle_closing_group_does_not_own_capacity() -> None:
    """Prevent a closing group with no owned task from blocking unrelated assignments."""

    old_batch_id = uuid4()
    old_artifact = _artifact(uid=1)
    old_group = _assigned_group(artifact_id=old_artifact.artifact_id)
    old_group.state = platform_work_worker_module._ArtifactGroupState.CLOSING

    new_batch_id = uuid4()
    new_artifact = _artifact(uid=2)
    new_assignment = _assignment(batch_id=new_batch_id, artifact=new_artifact, task=_task("new"))
    executor_started = asyncio.Event()

    async def execute_artifact_assignments(
        artifact_id: UUID,
        _assigned_work: _AssignedArtifactGroup,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assert artifact_id == new_artifact.artifact_id
        executor_started.set()
        await close_requested.wait()

    class _Platform:
        request_count = 0

        async def request_miner_task_work(self, **kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            self.request_count += 1
            assert kwargs["active_attempts"] == ()
            return (new_assignment,)

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    platform = _Platform()
    worker = PlatformWorkWorker(
        platform=platform,  # type: ignore[arg-type]
        execute_artifact_assignments=execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._active_artifacts[(old_batch_id, old_artifact.artifact_id)] = old_group

    try:
        await _run_once_and_consume_platform_work(worker)
        await asyncio.wait_for(executor_started.wait(), timeout=1)

        assert platform.request_count == 1
        assert (new_batch_id, new_artifact.artifact_id) in worker._active_artifacts
        assert worker._active_artifacts[(new_batch_id, new_artifact.artifact_id)].local_inflight_count() == 1
    finally:
        await worker._cancel_artifact_group_tasks()


async def test_worker_polls_platform_with_unstarted_admission_waiter() -> None:
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("claimed"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    assert group.put_nowait(assignment)
    group.mark_dispatch_ready()
    claimed = group.claim_initial_for_dispatch(assignment)
    assert claimed is not None
    assert group.local_inflight_count() == 1
    assert len(group.reportable_identities()) == 1

    class _Platform:
        async def request_miner_task_work(self, **kwargs: object) -> tuple[object, ...]:
            assert kwargs["active_attempts"] == group.reportable_identities()
            return ()

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        monotonic_clock=group.monotonic_clock,
        target_concurrency=2,
        max_active_artifacts=1,
    )
    worker._active_artifacts[(batch_id, artifact.artifact_id)] = group
    await worker.run_once()
    assert worker._work_request_task is not None
    await worker._work_request_task

    assert group.starting_records
    assert worker._local_inflight_count() == 1


async def test_worker_exhausted_start_wait_fails_delivery_after_extra_five_minutes() -> None:
    """Bound task-start waiting while submitting started sibling execution evidence first."""
    clock = _MonotonicClock()
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    running = _assignment(batch_id=batch_id, artifact=artifact, task=_task("running"))
    waiting = _assignment(batch_id=batch_id, artifact=artifact, task=_task("waiting"))
    started = asyncio.Event()
    finish_running = asyncio.Event()
    submitted: list[PlatformOwnedTaskResult | PlatformOwnedTaskExecution] = []

    class Platform:
        request_count = 0

        async def request_miner_task_work(self, **_kwargs):
            self.request_count += 1
            return (running, waiting) if self.request_count == 1 else ()

        def submit_miner_task_work_executions(self, executions):
            submitted.extend(executions)
            return tuple(_ack(execution) for execution in executions)

        def submit_miner_task_work_results(self, results):
            submitted.extend(results)
            return tuple(_ack(result) for result in results)

    async def executor(_artifact_id, work, close_requested, results):
        work.mark_dispatch_ready()
        first = await work.claim_for_dispatch()
        first.mark_started(uuid4())
        started.set()
        await finish_running.wait()
        results.put_nowait(_platform_execution(batch_id=batch_id, artifact=artifact, task=running.task))
        await close_requested.wait()

    platform = Platform()
    worker = PlatformWorkWorker(
        platform=platform,
        execute_artifact_assignments=executor,
        target_concurrency=2,
        max_active_artifacts=1,
        monotonic_clock=clock,
    )
    try:
        await _run_once_and_consume_platform_work(worker)
        await asyncio.wait_for(started.wait(), timeout=1)
        group = next(iter(worker._active_artifacts.values()))
        clock.advance(301)
        await worker.run_once()
        assert group.local_inflight_count() == 2
        assert not submitted
        assert not group.close_requested.is_set()

        clock.advance(300)
        await worker.run_once()
        assert group.close_requested.is_set()
        assert group.local_inflight_count() == 1
        assert platform.request_count == 1
        assert not submitted
        finish_running.set()
        for _ in range(100):
            await worker.run_once()
            if len(submitted) == 2:
                break
            await asyncio.sleep(0.01)
        outcomes = {result.task_id: result for result in submitted}
        assert isinstance(submitted[0], PlatformOwnedTaskExecution)
        assert submitted[0].task_id == running.task.task_id
        failure = outcomes[waiting.task.task_id]
        assert isinstance(failure, PlatformOwnedTaskResult)
        assert failure.result is None
        assert failure.terminal_attempt.error_code == "validator_internal_timeout"
        assert failure.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
    finally:
        finish_running.set()
        worker._request_all_artifact_groups_close()
        await worker._cancel_artifact_group_tasks()
        await worker._cancel_work_request_task()


async def test_worker_defers_delivery_failure_until_started_sibling_result_is_collected() -> None:
    """Prevent platform-wide dispatch failure from racing ahead of a started sibling result."""

    batch_id = uuid4()
    artifact = _artifact(uid=1)
    delivery_assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("delivery"))
    sibling_assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("sibling"))
    delivery_emitted = asyncio.Event()
    release_sibling = asyncio.Event()
    submitted: list[tuple[PlatformOwnedTaskResult, ...]] = []

    class _Platform:
        def __init__(self) -> None:
            self.requested = False

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            if self.requested:
                return ()
            self.requested = True
            return (delivery_assignment, sibling_assignment)

        def submit_miner_task_work_results(
            self,
            results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            submitted.append(results)
            return tuple(_ack(result) for result in results)

    async def delivery_then_sibling_executor(
        _artifact_id: UUID,
        assigned_work,
        _close_requested: asyncio.Event,
        result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assigned_work.mark_dispatch_ready()
        delivery_claim = await assigned_work.claim_for_dispatch()
        delivery_claim.mark_started(uuid4())
        sibling_claim = await assigned_work.claim_for_dispatch()
        sibling_claim.mark_started(uuid4())

        await result_queue.put(
            _platform_result(
                assignment=delivery_claim.assignment,
                terminal_effect=MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE,
            )
        )
        delivery_emitted.set()
        await release_sibling.wait()
        await result_queue.put(
            _platform_result(
                assignment=sibling_claim.assignment,
                terminal_effect=MinerTaskAttemptTerminalEffect.TASK_RESULT,
            )
        )

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=delivery_then_sibling_executor,
        target_concurrency=2,
        max_active_artifacts=2,
    )

    await _run_once_and_consume_platform_work(worker)
    await asyncio.wait_for(delivery_emitted.wait(), timeout=1)
    await worker.run_once()

    assert submitted == []
    assert len(worker._active_attempts()) == 2
    assert {(identity.task_id, identity.attempt_number) for identity in worker._active_attempts()} == {
        (delivery_assignment.task.task_id, delivery_assignment.attempt_number),
        (sibling_assignment.task.task_id, sibling_assignment.attempt_number),
    }
    assert worker._results_pending_submission == []

    release_sibling.set()
    task = next(iter(worker._active_artifacts.values())).task
    assert task is not None
    await asyncio.wait_for(task, timeout=1)
    await worker.run_once()

    assert len(submitted) == 1
    assert [result.task_id for result in submitted[0]] == [
        sibling_assignment.task.task_id,
        delivery_assignment.task.task_id,
    ]
    assert submitted[0][0].terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.TASK_RESULT
    assert submitted[0][1].terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
    assert worker._results_pending_submission == []
    assert worker._active_artifacts == {}


async def test_worker_keeps_same_artifact_assignments_separate_across_batches() -> None:
    """Future failure: a repeated artifact ID must not merge work from different batches."""
    first_batch_id = uuid4()
    second_batch_id = uuid4()
    artifact = _artifact(uid=1)
    first = _assignment(batch_id=first_batch_id, artifact=artifact, task=_task("first"))
    second = _assignment(batch_id=second_batch_id, artifact=artifact, task=_task("second"))
    started_batches: list[UUID] = []

    class _Platform:
        def __init__(self) -> None:
            self.request_count = 0

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            self.request_count += 1
            return (first,) if self.request_count == 1 else (second,)

        def submit_miner_task_work_results(self, _results: object) -> tuple[object, ...]:
            return ()

    async def idle_executor(
        _artifact_id: UUID,
        assigned_work,
        close_requested: asyncio.Event,
        _result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assigned_work.mark_dispatch_ready()
        claimed = await assigned_work.claim_for_dispatch()
        claimed.mark_started(uuid4())
        started_batches.append(claimed.assignment.batch_id)
        await close_requested.wait()

    clock = _MonotonicClock()
    worker = PlatformWorkWorker(
        monotonic_clock=clock,        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=idle_executor,
        target_concurrency=2,
        max_active_artifacts=2,
    )
    await _run_once_and_consume_platform_work(worker)
    await asyncio.sleep(0)
    clock.advance(10)
    await _run_once_and_consume_platform_work(worker)
    await asyncio.sleep(0)

    assert started_batches == [first_batch_id, second_batch_id]
    assert set(worker._active_artifacts) == {
        (first_batch_id, artifact.artifact_id),
        (second_batch_id, artifact.artifact_id),
    }
    assert {(attempt.batch_id, attempt.artifact_id, attempt.task_id) for attempt in worker._active_attempts()} == {
        (first_batch_id, artifact.artifact_id, first.task.task_id),
        (second_batch_id, artifact.artifact_id, second.task.task_id),
    }

    worker._request_all_artifact_groups_close()
    await worker._cancel_artifact_group_tasks()


async def test_worker_collects_all_results_before_clearing_closed_artifact_group() -> None:
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    assignments = tuple(
        _assignment(batch_id=batch_id, artifact=artifact, task=_task(f"task-{index}")) for index in range(2)
    )
    submitted: list[tuple[PlatformOwnedTaskResult, ...]] = []

    class _Platform:
        def __init__(self) -> None:
            self.requested = False

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            if self.requested:
                return ()
            self.requested = True
            return assignments

        def submit_miner_task_work_results(
            self,
            results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            submitted.append(results)
            return tuple(_ack(result) for result in results)

    async def finishing_executor(
        _artifact_id: UUID,
        assigned_work,
        _close_requested: asyncio.Event,
        result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assigned_work.mark_dispatch_ready()
        while True:
            try:
                claimed = assigned_work.claim_nowait_for_dispatch()
            except asyncio.QueueEmpty:
                break
            # Results represent completed task execution, so the claim must have crossed
            # the validator-session start boundary first.
            claimed.mark_started(uuid4())
            assignment = claimed.assignment
            await result_queue.put(_platform_result(assignment=assignment))

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=finishing_executor,
        target_concurrency=2,
        max_active_artifacts=1,
    )

    await _run_once_and_consume_platform_work(worker)
    task = next(iter(worker._active_artifacts.values())).task
    assert task is not None
    await asyncio.wait_for(task, timeout=1)
    await worker.run_once()

    assert len(submitted) == 1
    assert {result.task_id for result in submitted[0]} == {assignment.task.task_id for assignment in assignments}
    assert all(
        result.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.TASK_RESULT for result in submitted[0]
    )
    assert worker._active_artifacts == {}
    assert worker._results_pending_submission == []


async def test_same_batch_artifact_accepts_new_work_after_monitor_shutdown(tmp_path) -> None:
    """Retain a closing group until teardown, then accept later work without replaying results."""
    from harnyx_miner_sdk.sandbox_protocol import SandboxResourceStatus
    from validator.tests.fixtures.evaluation_runner import (
        _AdmittingSandbox,
        _assigned_task_test_context,
        _successful_execution,
    )

    runner, batch_id, artifact, first_task, _, _, _, _ = _assigned_task_test_context(tmp_path)
    first = _assignment(batch_id=batch_id, artifact=artifact, task=first_task)
    second = _assignment(batch_id=batch_id, artifact=artifact, task=_task("later"))
    teardown_started = asyncio.Event()
    allow_teardown = asyncio.Event()
    monitors = []
    transitions = []

    async def execute(_artifact_id, assigned_work, close, results):
        polled = asyncio.Event()
        swallowed = False

        class Sandbox(_AdmittingSandbox):
            async def resource_status(self):
                nonlocal swallowed
                monitors.append(asyncio.current_task())
                polled.set()
                try:
                    await asyncio.Future()
                except asyncio.CancelledError:
                    if swallowed:
                        raise
                    swallowed = True
                return SandboxResourceStatus(counter_status="ready", oom_kill_count=0, draining=False)

        class Orchestrator:
            async def execute(self, request, **_kwargs):
                await polled.wait()
                close.set()
                return _successful_execution(request)

        initial = await assigned_work.take_for_startup()
        assigned_work.mark_dispatch_ready()
        await runner.evaluate_assigned_task_queue(
            batch_id=batch_id,
            artifact=artifact,
            initial_assignments=(initial,),
            assigned_work=assigned_work,
            close_requested=close,
            result_queue=results,
            orchestrator=Orchestrator(),
            sandbox_client=Sandbox(),
        )
        assert all(monitor.done() for monitor in monitors)
        transitions.append("monitor joined")
        teardown_started.set()
        await allow_teardown.wait()
        transitions.append("sandbox removed")

    worker = PlatformWorkWorker(
        platform=object(),
        execute_artifact_assignments=execute,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    key = (batch_id, artifact.artifact_id)
    try:
        assert worker._enqueue_assignments((first,)) == {key}
        group = worker._active_artifacts[key]
        await asyncio.wait_for(teardown_started.wait(), 1)
        group.state = platform_work_worker_module._ArtifactGroupState.CLOSING
        worker._collect_closed_artifact_groups()
        assert worker._active_artifacts[key] is group
        assert worker._enqueue_assignments((second,)) == set()
        allow_teardown.set()
        done, _ = await asyncio.wait({group.task}, timeout=1)
        assert group.task in done
        group.task.result()
        worker._collect_closed_artifact_groups()
        assert key not in worker._active_artifacts
        assert transitions == ["monitor joined", "sandbox removed"]
        assert worker._enqueue_assignments((second,)) == {key}
        replacement = worker._active_artifacts[key]
        assert replacement is not group
        done, _ = await asyncio.wait({replacement.task}, timeout=1)
        assert replacement.task in done
        replacement.task.result()
        worker._collect_closed_artifact_groups()
        assert not worker._active_artifacts
        assert [result.task_id for result in worker._pending_executions] == [
            first.task.task_id,
            second.task.task_id,
        ]
        assert all(monitor.done() for monitor in monitors)
    finally:
        allow_teardown.set()
        for monitor in monitors:
            if not monitor.done():
                monitor.cancel()
        await worker._cancel_artifact_group_tasks()


async def test_worker_submits_deferred_delivery_failure_when_executor_closes_with_started_sibling() -> None:
    """Prevent a deferred delivery-wide failure from disappearing during executor-close cleanup."""

    batch_id = uuid4()
    artifact = _artifact(uid=1)
    delivery_assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("delivery"))
    sibling_assignment = _assignment(batch_id=batch_id, artifact=artifact, task=_task("sibling"))
    submitted: list[tuple[PlatformOwnedTaskResult, ...]] = []

    class _Platform:
        def __init__(self) -> None:
            self.requested = False

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            if self.requested:
                return ()
            self.requested = True
            return (delivery_assignment, sibling_assignment)

        def submit_miner_task_work_results(
            self,
            results: tuple[PlatformOwnedTaskResult, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            submitted.append(results)
            return tuple(_ack(result) for result in results)

    async def closing_executor(
        _artifact_id: UUID,
        assigned_work,
        _close_requested: asyncio.Event,
        result_queue: asyncio.Queue[PlatformOwnedTaskResult],
    ) -> None:
        assigned_work.mark_dispatch_ready()
        delivery_claim = await assigned_work.claim_for_dispatch()
        delivery_claim.mark_started(uuid4())
        sibling_claim = await assigned_work.claim_for_dispatch()
        sibling_claim.mark_started(uuid4())
        await result_queue.put(
            _platform_result(
                assignment=delivery_claim.assignment,
                terminal_effect=MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE,
            )
        )

    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=closing_executor,
        target_concurrency=2,
        max_active_artifacts=1,
    )

    await _run_once_and_consume_platform_work(worker)
    task = next(iter(worker._active_artifacts.values())).task
    assert task is not None
    await asyncio.wait_for(task, timeout=1)
    await worker.run_once()

    assert len(submitted) == 1
    assert [result.task_id for result in submitted[0]] == [delivery_assignment.task.task_id]
    assert submitted[0][0].terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
    assert worker._results_pending_submission == []
    assert worker._active_artifacts == {}


async def _unexpected_execute_artifact_assignments(*args: object, **kwargs: object) -> None:
    raise AssertionError("worker must not execute assignments in this test")


def _task(text: str) -> MinerTask:
    return MinerTask(
        task_id=uuid4(),
        query=Query(text=text),
        reference_answer=ReferenceAnswer(text=f"reference {text}"),
        budget_usd=0.05,
    )


def _artifact(*, uid: int) -> ScriptArtifactSpec:
    return ScriptArtifactSpec(
        uid=uid,
        artifact_id=uuid4(),
        content_hash=f"hash-{uid}",
        size_bytes=1,
        miner_hotkey_ss58=f"miner-hotkey-{uid}",
    )


def _assignment(
    *,
    batch_id: UUID,
    artifact: ScriptArtifactSpec,
    task: MinerTask,
    attempt_number: int = 1,
    max_attempts: int = 2,
) -> MinerTaskWorkAssignment:
    return MinerTaskWorkAssignment(
        batch_id=batch_id,
        artifact=artifact,
        task=task,
        attempt_number=attempt_number,
        max_attempts=max_attempts,
        assignment_token=f"{_ASSIGNMENT_TOKEN_PREFIX}-{attempt_number}",
    )


@pytest.mark.parametrize("finalization", ("release", "failure"))
async def test_expired_preparation_cannot_finalize_a_newer_preparation(finalization: str) -> None:
    """Late cleanup or failure from an expired preparation must not cancel its replacement."""
    artifact = _artifact(uid=54)
    assignment = _assignment(batch_id=uuid4(), artifact=artifact, task=_task("reoffered"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    clock = _MonotonicClock()
    group.monotonic_clock = clock
    group.put_nowait(assignment)
    group.mark_dispatch_ready()
    old_preparation = group.claim_nowait_for_dispatch()
    clock.advance(301)
    group.fail_expired_dispatches(now=clock(), dispatch_start_lease_seconds=300)
    group.result_queue.get_nowait()
    group.put_nowait(assignment)
    new_preparation = group.claim_nowait_for_dispatch()

    if finalization == "release":
        old_preparation.release_to_queue_if_live()
    else:
        assert not old_preparation.fail_before_start(_platform_result(assignment))

    assert new_preparation.is_live()
    assert group.local_inflight_count() == 1
    assert group.result_queue.empty()
    session_id = uuid4()
    new_preparation.mark_started(session_id)
    assert group.reportable_identities()[0].validator_session_id == session_id


async def test_admission_waiter_expires_without_resetting_dispatch_lease() -> None:
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=uuid4(), artifact=artifact, task=_task("waiting"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    clock = _MonotonicClock()
    group.monotonic_clock = clock
    group.put_nowait(assignment)
    group.mark_dispatch_ready()
    claimed = group.claim_nowait_for_dispatch()
    clock.advance(200.0)
    claimed.release_to_queue_if_live()
    # Confirmed container replacement re-announces readiness on the same OPEN group.
    group.mark_dispatch_ready()
    claimed = group.claim_nowait_for_dispatch()
    assert claimed.remaining_dispatch_seconds() == 100.0
    clock.advance(101.0)
    assert group.fail_expired_dispatches(now=clock(), dispatch_start_lease_seconds=300.0) == 1
    assert not claimed.is_live()
    with pytest.raises(RuntimeError):
        claimed.mark_started(uuid4())
    assert group.local_inflight_count() == 0
    failure = group.result_queue.get_nowait()
    assert failure.result is None
    assert failure.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
    assert group.result_queue.empty()


@pytest.mark.parametrize("closing", (False, True))
async def test_expired_preparation_cleanup_before_watchdog_cannot_renew_wait(closing: bool) -> None:
    """OOM cancellation at the deadline must publish failure before losing the waiting record."""
    artifact = _artifact(uid=54)
    assignment = _assignment(batch_id=uuid4(), artifact=artifact, task=_task("oom-waiting"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    clock = _MonotonicClock()
    group.monotonic_clock = clock
    group.put_nowait(assignment)
    group.mark_dispatch_ready()
    preparation = group.claim_nowait_for_dispatch()
    clock.advance(301)
    if closing:
        group.close_requested.set()

    preparation.release_to_queue_if_live()
    preparation.release_to_queue_if_live()

    assert group.local_inflight_count() == 0
    assert group.fail_expired_dispatches(now=clock(), dispatch_start_lease_seconds=300) == 0
    if not closing:
        failure = group.result_queue.get_nowait()
        assert failure.result is None
        assert failure.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
        assert failure.terminal_attempt.error_code == "validator_internal_timeout"
    assert group.result_queue.empty()


def _assigned_group(*, artifact_id: UUID) -> _AssignedArtifactGroup:
    return _AssignedArtifactGroup(
        artifact_id=artifact_id,
        state=platform_work_worker_module._ArtifactGroupState.OPEN,
        assignment_queue=asyncio.Queue(),
        close_requested=asyncio.Event(),
        result_queue=asyncio.Queue(),
        assignment_records={},
        starting_records={},
        monotonic_clock=_MonotonicClock(),
        dispatch_start_lease_seconds=300.0,
    )


def _platform_result(
    assignment: MinerTaskWorkAssignment | None = None,
    *,
    terminal_effect: MinerTaskAttemptTerminalEffect = MinerTaskAttemptTerminalEffect.TASK_RESULT,
    successful: bool = False,
    validator_session_id: UUID | None = None,
) -> PlatformOwnedTaskResult:
    batch_id = assignment.batch_id if assignment is not None else uuid4()
    artifact_id = assignment.artifact.artifact_id if assignment is not None else uuid4()
    task_id = assignment.task.task_id if assignment is not None else uuid4()
    attempt_number = assignment.attempt_number if assignment is not None else 1
    uid = assignment.artifact.uid if assignment is not None else 7
    session_id = validator_session_id or uuid4()
    now = datetime.now(UTC)
    session = Session(
        session_id=session_id,
        uid=uid,
        task_id=task_id,
        issued_at=now,
        expires_at=now + timedelta(minutes=5),
        budget_usd=assignment.task.budget_usd if assignment is not None else 0.05,
        status=SessionStatus.COMPLETED,
    )
    result = (
        MinerTaskRunSubmission(
            batch_id=batch_id,
            run=MinerTaskRun(
                session_id=session_id,
                uid=uid,
                artifact_id=artifact_id,
                task_id=task_id,
                response=Response(text="answer"),
                details=EvaluationDetails(
                    score_breakdown=ScoreBreakdown(
                        comparison_score=1.0,
                        total_score=1.0,
                        scoring_version="test",
                    )
                ),
                completed_at=now,
            ),
            score=1.0,
            session=session,
        )
        if successful
        else None
    )
    return PlatformOwnedTaskResult(
        batch_id=batch_id,
        artifact_id=artifact_id,
        task_id=task_id,
        attempt_number=attempt_number,
        result=result,
        terminal_attempt=MinerTaskAttemptAuditRecord(
            validator_session_id=session_id,
            batch_id=batch_id,
            artifact_id=artifact_id,
            task_id=task_id,
            attempt_number=attempt_number,
            uid=uid,
            miner_hotkey_ss58="miner-hotkey",
            started_at=now,
            finished_at=now,
            status=MinerTaskAttemptStatus.FAILED
            if terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
            else MinerTaskAttemptStatus.SUCCEEDED,
            error_code="artifact_setup_failed"
            if terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
            else None,
            error_summary_code="artifact_setup_failed"
            if terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE
            else None,
            retry_decision=MinerTaskAttemptRetryDecision.WILL_NOT_RETRY,
            terminal_effect=terminal_effect,
            max_attempts=2,
            execution_log=(),
        ),
    )


def _platform_execution(
    *,
    batch_id: UUID,
    artifact: ScriptArtifactSpec,
    task: MinerTask,
) -> PlatformOwnedTaskExecution:
    issued_at = datetime.now(UTC)
    session_id = uuid4()
    return PlatformOwnedTaskExecution(
        batch_id=batch_id,
        artifact=artifact,
        task=task,
        artifact_id=artifact.artifact_id,
        task_id=task.task_id,
        attempt_number=1,
        max_attempts=2,
        validator_session_id=session_id,
        uid=artifact.uid,
        miner_hotkey_ss58=artifact.miner_hotkey_ss58 or "miner-hotkey",
        started_at=issued_at,
        execution_completed_at=issued_at,
        response=Response(text="answer"),
        session=Session(
            session_id=session_id,
            uid=artifact.uid,
            task_id=task.task_id,
            issued_at=issued_at,
            expires_at=issued_at + timedelta(minutes=5),
            budget_usd=task.budget_usd,
            status=SessionStatus.COMPLETED,
        ),
        usage=TokenUsageSummary.empty(),
        total_tool_usage=ToolUsageSummary.zero(),
    )


async def test_completed_chunk_rotates_while_another_artifact_is_slow():
    """A finished chunk can rotate without losing a slow sibling or a closing container's slot."""
    batch_id = uuid4()
    artifacts = tuple(_artifact(uid=index + 1) for index in range(11))
    chunks = tuple(
        tuple(
            _assignment(batch_id=batch_id, artifact=artifact, task=_task(f"{artifact.uid}-{index}"))
            for index in range(3)
        )
        for artifact in artifacts
    )
    started = {artifact.artifact_id: asyncio.Event() for artifact in artifacts}
    hold_other_chunks = asyncio.Event()
    fast_results_ready = asyncio.Event()
    cleanup_started = asyncio.Event()
    finish_cleanup = asyncio.Event()
    submissions = []

    class Platform:
        async def request_miner_task_work(self, **kwargs):
            active_ids = {attempt.artifact_id for attempt in kwargs["active_attempts"]}
            return () if artifacts[-1].artifact_id in active_ids else chunks[-1]

        def submit_miner_task_work_executions(self, executions):
            submissions.extend(executions)
            return tuple(_ack(execution) for execution in executions)

    async def execute(artifact_id, assigned_work, close_requested, result_queue):
        assigned_work.mark_dispatch_ready()
        executions = []
        for _ in range(3):
            claimed = assigned_work.claim_nowait_for_dispatch()
            assignment = claimed.assignment
            execution = _platform_execution(batch_id=batch_id, artifact=assignment.artifact, task=assignment.task)
            claimed.mark_started(execution.validator_session_id)
            executions.append(execution)
        started[artifact_id].set()
        if artifact_id != artifacts[1].artifact_id:
            await hold_other_chunks.wait()
        for execution in executions:
            await result_queue.put(execution)
        if artifact_id == artifacts[1].artifact_id:
            fast_results_ready.set()
            await close_requested.wait()
            cleanup_started.set()
            await finish_cleanup.wait()
        else:
            await close_requested.wait()

    clock = _MonotonicClock()
    worker = PlatformWorkWorker(
        monotonic_clock=clock,        platform=Platform(),
        execute_artifact_assignments=execute,
        target_concurrency=30,
        max_active_artifacts=10,
    )
    try:
        worker._enqueue_assignments(tuple(a for chunk in chunks[:10] for a in chunk))
        await asyncio.wait_for(asyncio.gather(*(started[a.artifact_id].wait() for a in artifacts[:10])), 1)
        await asyncio.wait_for(fast_results_ready.wait(), 1)
        await worker.run_once()
        await asyncio.wait_for(cleanup_started.wait(), 1)
        await _wait_for_work_request_done(worker)
        await worker.run_once()
        assert len(submissions) == 3
        assert worker._active_artifact_capacity_count() == 10
        assert not started[artifacts[-1].artifact_id].is_set()
        assert len(worker._active_attempts()) == 27
        retiring = worker._active_artifacts[(batch_id, artifacts[1].artifact_id)]
        finish_cleanup.set()
        await asyncio.wait_for(retiring.task, 1)
        clock.advance(10)
        await _run_once_and_consume_platform_work(worker)
        await asyncio.wait_for(started[artifacts[-1].artifact_id].wait(), 1)
        assert worker._active_artifact_capacity_count() == 10
        assert len(worker._active_attempts()) == 30
        assert not hold_other_chunks.is_set()
        assert len(submissions) == 3
        assert {attempt.artifact_id for attempt in worker._active_attempts()} == {
            artifact.artifact_id for artifact in artifacts if artifact != artifacts[1]
        }
    finally:
        finish_cleanup.set()
        await worker._cancel_work_request_task()
        await worker._cancel_artifact_group_tasks()


def _ack(
    result: PlatformOwnedTaskResult | PlatformOwnedTaskExecution,
    *,
    outcome: str = "accepted",
    reason_code: str | None = None,
    reason: str | None = None,
) -> PlatformTaskResultAcknowledgement:
    return PlatformTaskResultAcknowledgement(
        batch_id=result.batch_id,
        artifact_id=result.artifact_id,
        task_id=result.task_id,
        attempt_number=result.attempt_number,
        outcome=outcome,
        canonical=True,
        reason_code=reason_code,
        reason=reason,
    )


async def test_closing_group_without_assignments_retains_capacity_until_owned_task_finishes():
    """Physical removal ownership must count even after the last assignment was submitted."""
    batch_id = uuid4()
    artifact = _artifact(uid=1)
    group = _assigned_group(artifact_id=artifact.artifact_id)
    release = asyncio.Event()
    group.task = asyncio.create_task(release.wait())
    group.close_intake()

    class Platform:
        async def request_miner_task_work(self, **kwargs):
            raise AssertionError("owned removal still consumes the artifact slot")

    worker = PlatformWorkWorker(
        platform=Platform(),
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
    )
    worker._active_artifacts[(batch_id, artifact.artifact_id)] = group
    try:
        await worker.run_once()
        assert not group.shutdown_requested
        worker._stop.set()
        # The real runtime group receives this same event at construction.
        group.service_stop = worker._stop
        assert group.shutdown_requested
    finally:
        release.set()
        await group.task


@pytest.mark.parametrize("lost_acknowledgement", (False, True))
@pytest.mark.parametrize("save_state", ("installed", "temporary"))
@pytest.mark.parametrize(
    "incomplete_staging", (None, b"", b'{"batch_id":'), ids=("clean", "empty", "truncated"),
)
async def test_restart_replays_saved_result_before_polling_or_execution(
    tmp_path, lost_acknowledgement, save_state, incomplete_staging,
):
    from harnyx_validator.infrastructure.state.run_progress import FileBackedRunProgress

    result = _platform_result(successful=True)
    original = FileBackedRunProgress(tmp_path)
    if save_state == "installed":
        original.persist_pending(result)
    else:
        (original.pending_store.root / ".pending-crash").write_text(result.model_dump_json())
    if incomplete_staging is not None:
        (original.pending_store.root / ".pending-incomplete").write_bytes(incomplete_staging)
    accepted = set()
    events = []
    fail_once = lost_acknowledgement

    class Platform:
        def submit_miner_task_work_results(self, results):
            nonlocal fail_once
            assert tuple(results) == (result,)
            events.append("submit")
            accepted.add(result.terminal_attempt.validator_session_id)
            if fail_once:
                fail_once = False
                raise ConnectionError("response lost after acceptance")
            return (_ack(result, reason_code="already_accepted"),)

        async def request_miner_task_work(self, **kwargs):
            assert accepted
            assert list(FileBackedRunProgress(tmp_path).pending_submissions()) == []
            events.append("poll")
            return ()

    worker = PlatformWorkWorker(
        platform=Platform(), execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1, max_active_artifacts=1,
        submission_store=FileBackedRunProgress(tmp_path),
    )
    try:
        await worker.run_once()
        if lost_acknowledgement:
            assert events == ["submit"]
            assert list(FileBackedRunProgress(tmp_path).pending_submissions()) == [result]
            await worker.run_once()
        if worker._work_request_task is not None:
            await worker._work_request_task
        assert events[-1] == "poll"
        assert len(accepted) == 1
        assert list(FileBackedRunProgress(tmp_path).pending_submissions()) == []
        if incomplete_staging is not None:
            assert (original.pending_store.root / ".incomplete-incomplete").read_bytes() == incomplete_staging
            assert not (original.pending_store.root / ".pending-incomplete").exists()
    finally:
        await worker._cancel_work_request_task()
        await worker._cancel_scoreable_execution_request_task()


@pytest.mark.parametrize("healthy_copy", ("none", "other_result", "same_result_staged"))
@pytest.mark.parametrize("damage", ("truncated", "wrong_filename"))
async def test_restart_replays_recoverable_results_and_resumes_polling(tmp_path, healthy_copy, damage):
    from harnyx_validator.infrastructure.state.run_progress import FileBackedRunProgress

    original = FileBackedRunProgress(tmp_path)
    result = _platform_result(successful=True)
    original.persist_pending(result)
    directory = original.pending_store.root
    committed = next(directory.glob("result-*.json"))
    if healthy_copy == "same_result_staged":
        (directory / ".pending-crash").write_bytes(committed.read_bytes())
    elif healthy_copy == "other_result":
        result = _platform_result(successful=True)
        original.persist_pending(result)
    damaged = b"{" if damage == "truncated" else _platform_result(successful=True).model_dump_json().encode()
    committed.write_bytes(damaged)
    events = []

    class Platform:
        def submit_miner_task_work_results(self, results):
            assert tuple(results) == (result,)
            events.append("submit")
            return (_ack(result, reason_code="already_accepted"),)

        async def request_miner_task_work(self, **kwargs):
            events.append("poll")
            return ()

    worker = PlatformWorkWorker(
        platform=Platform(), execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        submission_store=FileBackedRunProgress(tmp_path), target_concurrency=1, max_active_artifacts=1,
    )
    try:
        await worker.run_once()
        await worker._work_request_task
        assert events == (["poll"] if healthy_copy == "none" else ["submit", "poll"])
        assert [p.read_bytes() for p in directory.glob(".corrupt-*")] == [damaged]
        assert list(FileBackedRunProgress(tmp_path).pending_submissions()) == []
    finally:
        await worker._cancel_work_request_task()
        await worker._cancel_scoreable_execution_request_task()


async def test_platform_outage_keeps_recovery_to_one_bounded_window():
    yielded = 0
    result = _platform_result(successful=True)

    class Store:
        def pending_submissions(self):
            nonlocal yielded
            for _ in range(250):
                yielded += 1
                yield result

    class Platform:
        def submit_miner_task_work_results(self, results):
            raise ConnectionError("Platform unavailable")

    worker = PlatformWorkWorker(
        platform=Platform(), execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        submission_store=Store(), target_concurrency=1, max_active_artifacts=1,
    )
    for _ in range(4):
        await worker.run_once()
    assert yielded == 100
    assert worker._work_request_task is None


async def test_busy_validator_reports_exact_contact_while_submission_is_blocked(monkeypatch):
    monkeypatch.setattr(platform_work_worker_module, "_ATTEMPT_CONTACT_INTERVAL_SECONDS", 0.01)
    result = _platform_result(successful=False)
    release = ThreadEvent()
    reported = asyncio.Event()
    contacts = []

    class Platform:
        def submit_miner_task_work_results(self, results):
            release.wait(timeout=5)
            return ()

        async def request_miner_task_work(self, *, active_attempts, target_concurrency, **kwargs):
            contacts.append((active_attempts, target_concurrency))
            reported.set()
            return (_assignment(batch_id=uuid4(), artifact=_artifact(uid=1), task=_task("new batch")),)

    worker = PlatformWorkWorker(
        platform=Platform(),
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=4,
        max_active_artifacts=2,
    )
    worker._results_pending_submission.append(result)
    worker.start()
    try:
        await asyncio.wait_for(reported.wait(), timeout=2)
        attempts, concurrency = contacts[0]
        assert concurrency == 1
        assert [a.validator_session_id for a in attempts] == [result.terminal_attempt.validator_session_id]
        assert worker._active_artifacts == {}
        assert worker._work_request_task is None
    finally:
        release.set()
        await worker.stop()


async def test_saturated_validator_keeps_reporting_the_started_session(monkeypatch):
    monkeypatch.setattr(platform_work_worker_module, "_ATTEMPT_CONTACT_INTERVAL_SECONDS", 0.01)
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=uuid4(), artifact=artifact, task=_task("busy"))
    group = _assigned_group(artifact_id=artifact.artifact_id)
    assert group.put_nowait(assignment)
    startup = group.take_nowait_for_startup()
    group.mark_dispatch_ready()
    claimed = group.claim_initial_for_dispatch(startup)
    assert claimed is not None
    sid = uuid4()
    claimed.mark_started(sid)
    reports = []
    observed = asyncio.Event()

    class Platform:
        async def request_miner_task_work(self, *, target_concurrency, active_attempts, **kwargs):
            reports.append((target_concurrency, tuple(a.validator_session_id for a in active_attempts)))
            if len(reports) == 11:
                observed.set()
            return ()

    worker = PlatformWorkWorker(
        platform=Platform(), execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1, max_active_artifacts=1,
    )
    worker._active_artifacts[(assignment.batch_id, artifact.artifact_id)] = group
    worker.start()
    try:
        await asyncio.wait_for(observed.wait(), timeout=2)
        assert all(report == (1, (sid,)) for report in reports)
        assert worker._work_request_task is None
    finally:
        await worker.stop()


async def test_periodic_cleanup_passes_active_artifact_content_hashes_until_group_closes() -> None:
    artifact = _artifact(uid=1)
    assignment = _assignment(batch_id=uuid4(), artifact=artifact, task=_task("active"))
    release_group = asyncio.Event()
    group_started = asyncio.Event()
    cleanup_calls: list[frozenset[str]] = []
    cleanup_called = asyncio.Event()
    now = [100.0]

    class Platform:
        def __init__(self) -> None:
            self.sent = False

        async def request_miner_task_work(self, **_kwargs):
            if not self.sent:
                self.sent = True
                return (assignment,)
            return ()

        async def submit_miner_task_result(self, _result):
            return None

    async def execute_artifact(artifact_id, assigned_work, close_requested, result_queue):
        del artifact_id, result_queue
        await assigned_work.take_for_startup()
        group_started.set()
        await release_group.wait()
        await close_requested.wait()

    def periodic_cleanup(active_hashes: frozenset[str]) -> None:
        cleanup_calls.append(active_hashes)
        cleanup_called.set()

    worker = PlatformWorkWorker(
        platform=Platform(),
        execute_artifact_assignments=execute_artifact,
        target_concurrency=4,
        max_active_artifacts=2,
        monotonic_clock=lambda: now[0],
        periodic_cleanup=periodic_cleanup,
        cleanup_interval_seconds=60.0,
    )

    await worker.run_once()
    await asyncio.sleep(0)
    await worker.run_once()
    await asyncio.wait_for(group_started.wait(), timeout=2)

    # First cleanup tick while artifact group is active protects its content_hash.
    now[0] += 61.0
    await worker.run_once()
    await asyncio.wait_for(cleanup_called.wait(), timeout=2)
    await worker.run_once()
    assert cleanup_calls == [frozenset({artifact.content_hash})]

    # Close the group and run another cleanup tick; hash is no longer protected.
    cleanup_called.clear()
    release_group.set()
    for group in worker._active_artifacts.values():
        group.close_intake()
    await asyncio.sleep(0.05)
    now[0] += 61.0
    await worker.run_once()
    await asyncio.wait_for(cleanup_called.wait(), timeout=2)
    await worker.run_once()
    assert cleanup_calls == [frozenset({artifact.content_hash}), frozenset()]


async def test_platform_work_worker_stop_stops_admissions_and_flushes_pending_submissions() -> None:
    """Future failure: shutdown must flush durable pending submissions before exiting and stop new admissions."""
    batch_id = uuid4()
    artifact = _artifact(uid=9)
    task = _task("flush-on-stop")
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=task)
    result = _platform_result(_assignment(batch_id=batch_id, artifact=artifact, task=_task("flush-result")))

    class _Recorder:
        def __init__(self) -> None:
            self.persisted: list[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] = []
            self.acknowledged: list[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] = []

        def persist_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            self.persisted.append(item)

        def acknowledge_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            self.acknowledged.append(item)

        def pending_submissions(self):
            return iter(())

    class _Platform:
        def __init__(self) -> None:
            self.submitted_executions: list[PlatformOwnedTaskExecution] = []
            self.submitted_results: list[PlatformOwnedTaskResult] = []
            self.work_requests = 0

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            self.work_requests += 1
            return ()

        def submit_miner_task_work_executions(
            self, executions: tuple[PlatformOwnedTaskExecution, ...]
        ) -> tuple[object, ...]:
            self.submitted_executions.extend(executions)
            return tuple(_ack(item) for item in executions)

        def submit_miner_task_work_results(
            self, results: tuple[PlatformOwnedTaskResult, ...]
        ) -> tuple[object, ...]:
            self.submitted_results.extend(results)
            return tuple(_ack(item) for item in results)

    recorder = _Recorder()
    platform = _Platform()
    worker = PlatformWorkWorker(
        platform=platform,  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=2,
        max_active_artifacts=1,
        poll_interval_seconds=60.0,
        submission_store=recorder,
    )
    worker.start()
    await asyncio.sleep(0.02)
    requests_before_stop = platform.work_requests

    worker._persist_pending(execution)
    worker._pending_executions.append(execution)
    worker._persist_pending(result)
    worker._results_pending_submission.append(result)

    await worker.stop(timeout=2.0)

    assert platform.submitted_executions == [execution]
    assert platform.submitted_results == [result]
    assert recorder.acknowledged == [execution, result]
    assert worker._pending_executions == []
    assert worker._results_pending_submission == []
    assert platform.work_requests == requests_before_stop


async def test_platform_work_worker_stop_preserves_unflushed_pending_submissions_on_timeout() -> None:
    """Future failure: a stalled flush during shutdown must exit within budget and keep durable state unacknowledged."""
    import threading

    batch_id = uuid4()
    artifact = _artifact(uid=10)
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=_task("slow-flush"))
    release_submit = threading.Event()

    class _Recorder:
        def __init__(self) -> None:
            self.acknowledged: list[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] = []

        def persist_pending(self, _item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            return None

        def acknowledge_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            self.acknowledged.append(item)

        def pending_submissions(self):
            return iter(())

    class _SlowPlatform:
        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            return ()

        def submit_miner_task_work_executions(
            self, _executions: tuple[PlatformOwnedTaskExecution, ...]
        ) -> tuple[object, ...]:
            release_submit.wait(timeout=2.0)
            return ()

    recorder = _Recorder()
    worker = PlatformWorkWorker(
        platform=_SlowPlatform(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=1,
        max_active_artifacts=1,
        poll_interval_seconds=60.0,
        submission_store=recorder,
    )
    worker.start()
    await asyncio.sleep(0.02)
    worker._pending_executions.append(execution)

    try:
        await asyncio.wait_for(worker.stop(timeout=0.1), timeout=1.0)
    finally:
        release_submit.set()

    assert recorder.acknowledged == []
    assert worker._pending_executions == [execution]


async def test_platform_work_worker_stop_collects_scoring_and_artifact_results_finishing_in_cancel_race() -> None:
    """Future failure: tasks finishing during shutdown cancellation must still persist and flush durable outputs."""
    batch_id = uuid4()
    artifact = _artifact(uid=11)
    execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=_task("race-artifact"))
    scoring_execution = _platform_execution(batch_id=batch_id, artifact=artifact, task=_task("race-scoring"))
    scoring_result = _platform_result(_assignment(batch_id=batch_id, artifact=artifact, task=scoring_execution.task))
    scoring_started = asyncio.Event()
    artifact_started = asyncio.Event()

    class _Recorder:
        def __init__(self) -> None:
            self.persisted: list[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] = []
            self.acknowledged: list[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] = []

        def persist_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            self.persisted.append(item)

        def acknowledge_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
            self.acknowledged.append(item)

        def pending_submissions(self):
            return iter(())

    class _Platform:
        def __init__(self) -> None:
            self.submitted_executions: list[PlatformOwnedTaskExecution] = []
            self.submitted_results: list[PlatformOwnedTaskResult] = []
            self.scoring_offered = False
            self.work_offered = False

        async def request_miner_task_work(self, **_kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            if not self.work_offered:
                self.work_offered = True
                return (_assignment(batch_id=batch_id, artifact=artifact, task=execution.task),)
            return ()

        def request_scoreable_miner_task_work_executions(
            self, **_kwargs: object
        ) -> tuple[PlatformOwnedTaskExecution, ...]:
            if not self.scoring_offered:
                self.scoring_offered = True
                return (scoring_execution,)
            return ()

        def submit_miner_task_work_executions(
            self, executions: tuple[PlatformOwnedTaskExecution, ...]
        ) -> tuple[object, ...]:
            self.submitted_executions.extend(executions)
            return tuple(_ack(item) for item in executions)

        def submit_miner_task_work_results(
            self, results: tuple[PlatformOwnedTaskResult, ...]
        ) -> tuple[object, ...]:
            self.submitted_results.extend(results)
            return tuple(_ack(item) for item in results)

    async def execute_artifact(_artifact_id, assigned_work, _close_requested, result_queue):
        await assigned_work.take_for_startup()
        artifact_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            result_queue.put_nowait(execution)
            raise

    async def score_execution(_exec: PlatformOwnedTaskExecution) -> PlatformOwnedTaskResult:
        scoring_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Simulates a scoring task that finishes returning its result in the cancellation race.
            return scoring_result
        raise AssertionError("unreachable")

    recorder = _Recorder()
    platform = _Platform()
    worker = PlatformWorkWorker(
        platform=platform,  # type: ignore[arg-type]
        execute_artifact_assignments=execute_artifact,
        score_execution_by_model=_score_execution_by_model(score_execution),
        scoring_slot_config=_single_model_scoring_config(),
        target_concurrency=2,
        max_active_artifacts=1,
        poll_interval_seconds=0.01,
        submission_store=recorder,
    )
    worker.start()
    await asyncio.wait_for(artifact_started.wait(), timeout=2.0)
    await asyncio.wait_for(scoring_started.wait(), timeout=2.0)

    await worker.stop(timeout=2.0)

    assert execution in recorder.persisted
    assert scoring_result in recorder.persisted
    assert platform.submitted_executions == [execution]
    assert platform.submitted_results == [scoring_result]
    assert recorder.acknowledged == [execution, scoring_result]


@pytest.mark.anyio
async def test_platform_work_worker_defers_owner_registration_during_recovery_heartbeat() -> None:
    execution = _platform_execution(batch_id=uuid4(), artifact=_artifact(uid=11), task=_task("recovery-heartbeat"))
    register_owner_flags: list[bool] = []
    fail_first_submit = True

    class _Recorder:
        def __init__(self) -> None:
            self.acknowledged: list[object] = []

        def persist_pending(self, item: object) -> None:
            _ = item

        def acknowledge_pending(self, item: object) -> None:
            self.acknowledged.append(item)

        def pending_submissions(self):
            return iter((execution,))

    class _Platform:
        async def request_miner_task_work(self, **kwargs: object) -> tuple[MinerTaskWorkAssignment, ...]:
            register_owner_flags.append(bool(kwargs.get("register_owner", True)))
            return ()

        def submit_miner_task_work_executions(
            self,
            executions: tuple[PlatformOwnedTaskExecution, ...],
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            nonlocal fail_first_submit
            if fail_first_submit:
                fail_first_submit = False
                raise RuntimeError("transient platform submit failure")
            return tuple(
                PlatformTaskResultAcknowledgement(
                    batch_id=item.batch_id,
                    artifact_id=item.artifact_id,
                    task_id=item.task_id,
                    attempt_number=item.attempt_number,
                    outcome="accepted",
                    canonical=True,
                )
                for item in executions
            )

        def submit_miner_task_work_results(
            self, _results: tuple[PlatformOwnedTaskResult, ...]
        ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
            return ()

    async def execute_artifact(*_args: object) -> None:
        return None

    now = [0.0]
    worker = PlatformWorkWorker(
        platform=_Platform(),  # type: ignore[arg-type]
        execute_artifact_assignments=execute_artifact,
        target_concurrency=1,
        max_active_artifacts=1,
        poll_interval_seconds=0.05,
        monotonic_clock=lambda: now[0],
        submission_store=_Recorder(),
    )

    # First run_once loads the persisted execution and fails transiently on submit.
    await worker.run_once()
    assert worker._initial_recovery_complete is False

    # A heartbeat sent while startup recovery is still pending MUST defer owner registration.
    attempts = tuple(a for a in worker._active_attempts() if a.validator_session_id is not None)
    assert len(attempts) == 1
    await worker._request_platform_work(attempts, target_concurrency=1)
    assert register_owner_flags == [False]

    # Second run_once flushes the recovered execution, completes recovery, and registers owner on work poll.
    await worker.run_once()
    assert worker._initial_recovery_complete is True
    assert worker._work_request_task is not None
    await worker._work_request_task
    assert register_owner_flags == [False, True]




async def test_exhausted_grant_is_submitted_without_closing_group_or_dropping_queued_sibling() -> None:
    batch_id, artifact = uuid4(), _artifact(uid=1)
    group = _assigned_group(artifact_id=artifact.artifact_id)
    failed = _assignment(batch_id=batch_id, artifact=artifact, task=_task("grant"), attempt_number=2)
    sibling = _assignment(batch_id=batch_id, artifact=artifact, task=_task("queued"))
    group.mark_dispatch_ready()
    group.put_nowait(failed)
    group.put_nowait(sibling)
    claim = await group.claim_for_dispatch()
    session_id = uuid4()
    claim.mark_started(session_id)
    failure = _platform_result(assignment=failed, validator_session_id=session_id)
    failure = failure.model_copy(update={"terminal_attempt": failure.terminal_attempt.model_copy(update={
        "status": MinerTaskAttemptStatus.FAILED,
        "error_code": "platform_tool_proxy_grant_failed",
        "error_summary_code": "platform_tool_proxy_grant_failed",
        "terminal_effect": MinerTaskAttemptTerminalEffect.ATTEMPT_FAILURE,
    })})
    group.result_queue.put_nowait(failure)
    worker = PlatformWorkWorker(
        platform=object(),  # type: ignore[arg-type]
        execute_artifact_assignments=_unexpected_execute_artifact_assignments,
        target_concurrency=2, max_active_artifacts=1,
    )
    worker._collect_results_for_group(group)
    assert worker._results_pending_submission == [failure]
    assert not group.close_requested.is_set()
    assert group.claim_nowait_for_dispatch().assignment == sibling
