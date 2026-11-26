from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from harnyx_commons.application.session_manager import SessionManager
from harnyx_commons.domain.miner_task import (
    EvaluationDetails,
    EvaluationTrace,
    MinerTask,
    Query,
    ReferenceAnswer,
    Response,
    ScoreBreakdown,
)
from harnyx_commons.domain.session import Session, SessionStatus, SessionUsage
from harnyx_commons.domain.tool_usage import ToolUsageSummary
from harnyx_commons.infrastructure.state.token_registry import InMemoryTokenRegistry
from harnyx_commons.sandbox.client import SandboxClient
from harnyx_miner_sdk.sandbox_protocol import SandboxAdmission
from harnyx_validator.application.dto.evaluation import (
    MinerTaskRunRequest,
    MinerTaskRunSubmission,
    MinerTaskWorkAssignment,
    PlatformOwnedTaskResult,
    ScriptArtifactSpec,
    TaskExecutionOutcome,
    TaskRunOutcome,
    TokenUsageSummary,
)
from harnyx_validator.application.ports.subtensor import ValidatorNodeInfo
from harnyx_validator.application.scheduler import SchedulerConfig
from harnyx_validator.application.services.evaluation_runner import (
    EvaluationRunner,
)
from harnyx_validator.domain.evaluation import MinerTaskRun
from harnyx_validator.infrastructure.state.run_progress import FileBackedRunProgress
from validator.tests.fixtures.fakes import FakeReceiptLog, FakeSessionRegistry
from validator.tests.fixtures.subtensor import FakeSubtensorClient


class _AdmittingSandbox(SandboxClient):
    @asynccontextmanager
    async def admission(self, limit_seconds, token):
        yield SandboxAdmission(
            reservation_id=uuid4().hex,
            generation="test",
            deadline_monotonic_ns=time.monotonic_ns() + int(limit_seconds * 1e9),
        )


class _AssignedWork:
    shutdown_requested = False

    def close_intake(self):
        pass

    def __init__(
        self,
        queued: tuple[MinerTaskWorkAssignment, ...] = (),
        result_queue: asyncio.Queue[PlatformOwnedTaskResult] | None = None,
    ) -> None:
        self.queue: asyncio.Queue[MinerTaskWorkAssignment] = asyncio.Queue()
        for assignment in queued:
            self.queue.put_nowait(assignment)
        self.result_queue = result_queue
        self.initial_claims: list[MinerTaskWorkAssignment] = []
        self.dispatch_claims: list[MinerTaskWorkAssignment] = []
        self.started: list[tuple[MinerTaskWorkAssignment, UUID]] = []
        self.failed_before_start: list[tuple[MinerTaskWorkAssignment, PlatformOwnedTaskResult]] = []

    async def take_for_startup(self) -> MinerTaskWorkAssignment:
        return await self.queue.get()

    def take_nowait_for_startup(self) -> MinerTaskWorkAssignment:
        return self.queue.get_nowait()

    def drain_for_setup_failure(self) -> tuple[MinerTaskWorkAssignment, ...]:
        drained: list[MinerTaskWorkAssignment] = []
        while True:
            try:
                drained.append(self.queue.get_nowait())
            except asyncio.QueueEmpty:
                return tuple(drained)

    def mark_dispatch_ready(self) -> None:
        return None

    def claim_initial_for_dispatch(self, assignment: MinerTaskWorkAssignment) -> _ClaimedAssignedTaskFake:
        self.initial_claims.append(assignment)
        return _ClaimedAssignedTaskFake(self, assignment)

    async def claim_for_dispatch(self) -> _ClaimedAssignedTaskFake:
        assignment = await self.queue.get()
        self.dispatch_claims.append(assignment)
        return _ClaimedAssignedTaskFake(self, assignment)

    def claim_nowait_for_dispatch(self) -> _ClaimedAssignedTaskFake:
        assignment = self.queue.get_nowait()
        self.dispatch_claims.append(assignment)
        return _ClaimedAssignedTaskFake(self, assignment)

    def _mark_started(self, assignment: MinerTaskWorkAssignment, validator_session_id: UUID) -> None:
        self.started.append((assignment, validator_session_id))

    def _fail_before_start(self, assignment: MinerTaskWorkAssignment, result: PlatformOwnedTaskResult) -> None:
        self.failed_before_start.append((assignment, result))
        if self.result_queue is not None:
            self.result_queue.put_nowait(result)


class _ClaimedAssignedTaskFake:
    def remaining_dispatch_seconds(self):
        return 300.0

    def is_live(self):
        return True

    def release_to_queue_if_live(self):
        pass

    def __init__(self, owner: _AssignedWork, assignment: MinerTaskWorkAssignment) -> None:
        self._owner = owner
        self._assignment = assignment

    @property
    def assignment(self) -> MinerTaskWorkAssignment:
        return self._assignment

    def mark_started(self, validator_session_id: UUID, **_: object) -> None:
        self._owner._mark_started(self._assignment, validator_session_id)

    def fail_before_start(self, result: PlatformOwnedTaskResult) -> bool:
        self._owner._fail_before_start(self._assignment, result)
        return True


def _progress(tmp_path: Path) -> FileBackedRunProgress:
    return FileBackedRunProgress(storage_root=tmp_path / "run-progress")


class _ClockSequence:
    def __init__(self, *values: datetime) -> None:
        self._values = list(values)
        self._last_value = values[-1] if values else None

    def __call__(self) -> datetime:
        if not self._values:
            if self._last_value is None:
                raise AssertionError("clock sequence exhausted")
            return self._last_value
        self._last_value = self._values.pop(0)
        return self._last_value


class _RecordingEvaluationStore:
    def __init__(self) -> None:
        self.records: list[MinerTaskRunSubmission] = []

    def record(self, result: MinerTaskRunSubmission) -> None:
        self.records.append(result)


def _assigned_task_test_context(
    tmp_path: Path,
    *,
    subtensor: FakeSubtensorClient | None = None,
    progress: FileBackedRunProgress | None = None,
    evaluation_records: _RecordingEvaluationStore | None = None,
    clock: _ClockSequence | None = None,
) -> tuple[
    EvaluationRunner,
    UUID,
    ScriptArtifactSpec,
    MinerTask,
    FakeSessionRegistry,
    FakeReceiptLog,
    FileBackedRunProgress,
    _RecordingEvaluationStore,
]:
    subtensor = FakeSubtensorClient() if subtensor is None else subtensor
    subtensor.validator_metadata = ValidatorNodeInfo(uid=41, version_key=None)
    session_registry = FakeSessionRegistry()
    session_manager = SessionManager(session_registry, InMemoryTokenRegistry())
    receipt_log = FakeReceiptLog()
    progress = _progress(tmp_path) if progress is None else progress
    evaluation_records = _RecordingEvaluationStore() if evaluation_records is None else evaluation_records
    runner = EvaluationRunner(
        subtensor_client=subtensor,
        session_manager=session_manager,
        evaluation_records=evaluation_records,
        receipt_log=receipt_log,
        config=SchedulerConfig(token_secret_bytes=8),
        clock=clock or _ClockSequence(datetime(2025, 10, 17, 12, 0, tzinfo=UTC)),
        progress=progress,
    )
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="assigned local recording"),
        reference_answer=ReferenceAnswer(text="reference"),
    )
    artifact = ScriptArtifactSpec(
        uid=7,
        artifact_id=uuid4(),
        content_hash="artifact-hash",
        size_bytes=128,
    )
    return runner, uuid4(), artifact, task, session_registry, receipt_log, progress, evaluation_records


def _successful_outcome(
    request: MinerTaskRunRequest,
    *,
    score: float = 0.75,
) -> TaskRunOutcome:
    return TaskRunOutcome(
        execution_completed_at=datetime(2025, 10, 17, 12, 2, tzinfo=UTC),
        run=MinerTaskRun(
            session_id=request.session_id,
            uid=request.uid,
            artifact_id=request.artifact_id,
            task_id=request.task.task_id,
            response=Response(text=f"answer {request.task.query.text}"),
            details=EvaluationDetails(
                score_breakdown=ScoreBreakdown(
                    comparison_score=score,
                    total_score=score,
                    scoring_version="v1",
                ),
                total_tool_usage=ToolUsageSummary.zero(),
            ),
            completed_at=datetime(2025, 10, 17, 12, 10, tzinfo=UTC),
        ),
        usage=TokenUsageSummary.empty(),
    )


def _successful_execution(
    request: MinerTaskRunRequest,
    *,
    completed_at: datetime | None = None,
) -> TaskExecutionOutcome:
    return TaskExecutionOutcome(
        batch_id=request.batch_id,
        artifact_id=request.artifact_id,
        task=request.task,
        session=Session(
            session_id=request.session_id,
            uid=request.uid,
            task_id=request.task.task_id,
            issued_at=datetime(2025, 10, 17, 12, 0, tzinfo=UTC),
            expires_at=datetime(2025, 10, 17, 12, 5, tzinfo=UTC),
            budget_usd=request.task.budget_usd,
            usage=SessionUsage(),
            status=SessionStatus.ACTIVE,
        ),
        uid=request.uid,
        response=Response(text=f"execution {request.task.query.text}"),
        execution_completed_at=completed_at or datetime(2025, 10, 17, 12, 3, tzinfo=UTC),
        usage=TokenUsageSummary.empty(),
        total_tool_usage=ToolUsageSummary.zero(),
        trace=EvaluationTrace(entrypoint_invocation_ms=12.0, scoring_ms=0.0),
    )
