"""Background worker for platform-owned miner-task assignments."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from harnyx_validator.application.assigned_work import (
    TASK_START_TIMEOUT_SECONDS,
    AssignedArtifactWork,
    task_start_timeout_result,
)
from harnyx_validator.application.dto.evaluation import (
    MinerTaskAttemptTerminalEffect,
    MinerTaskWorkAssignment,
    PlatformOwnedTaskExecution,
    PlatformOwnedTaskResult,
)
from harnyx_validator.application.ports.platform import PlatformPort, PlatformTaskAttemptIdentity
from harnyx_validator.application.ports.progress import PendingSubmissionRecorder
from harnyx_validator.infrastructure.observability.sentry import capture_exception

logger = logging.getLogger("harnyx_validator.platform_work_worker")
_PLATFORM_WORK_DISPATCH_START_LEASE_SECONDS = TASK_START_TIMEOUT_SECONDS
"""Bounded dispatch-start lease.

This starts after artifact startup and includes one additional five-minute
chance to obtain execution admission. Expiry fails the validator delivery.
"""

ArtifactAssignmentExecutor = Callable[
    [
        UUID,
        AssignedArtifactWork,
        asyncio.Event,
        asyncio.Queue[PlatformOwnedTaskResult | PlatformOwnedTaskExecution],
    ],
    Coroutine[Any, Any, None],
]
ScoringExecutor = Callable[[PlatformOwnedTaskExecution], Coroutine[Any, Any, PlatformOwnedTaskResult]]
_AssignmentKey = tuple[UUID, UUID, UUID, int]
_ArtifactGroupKey = tuple[UUID, UUID]


@dataclass(frozen=True, slots=True)
class ScoringSlotConfigEntry:
    model: str
    slot_limit: int
    fallback_models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        model = self.model.strip()
        if not model:
            raise ValueError("scoring slot model must be non-empty")
        if model != self.model:
            object.__setattr__(self, "model", model)
        fallback_models = tuple(candidate.strip() for candidate in self.fallback_models)
        if any(not candidate for candidate in fallback_models):
            raise ValueError("scoring slot fallback_models must contain non-empty model ids")
        if len(frozenset(fallback_models)) != len(fallback_models):
            raise ValueError("scoring slot fallback_models must be unique")
        if model in fallback_models:
            raise ValueError("scoring slot fallback_models must not include the primary model")
        if fallback_models != self.fallback_models:
            object.__setattr__(self, "fallback_models", fallback_models)
        if self.slot_limit < 1:
            raise ValueError("scoring slot_limit must be positive")


@dataclass(frozen=True, slots=True)
class ScoringSlotConfig:
    entries: tuple[ScoringSlotConfigEntry, ...]

    def __post_init__(self) -> None:
        entries = tuple(self.entries)
        if not entries:
            raise ValueError("scoring slot entries must be non-empty")
        models = tuple(entry.model for entry in entries)
        if len(frozenset(models)) != len(models):
            raise ValueError("scoring slot models must be unique")
        object.__setattr__(self, "entries", entries)

    @property
    def total_slot_limit(self) -> int:
        return sum(entry.slot_limit for entry in self.entries)


class _ArtifactGroupState(StrEnum):
    OPEN = "open"
    CLOSING = "closing"


class _AssignmentState(StrEnum):
    STARTUP_RESERVED = "startup_reserved"
    DISPATCHABLE_QUEUED = "dispatchable_queued"
    STARTED = "started"


@dataclass(slots=True)
class _AssignmentRecord:
    assignment: MinerTaskWorkAssignment
    reserved_at: float
    state: _AssignmentState
    dispatchable_at: float | None = None
    session_id: UUID | None = None
    started_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class _ActiveScoringRecord:
    identity: PlatformTaskAttemptIdentity
    model: str


@dataclass(slots=True)
class _ClaimedAssignment:
    group: _AssignedArtifactGroup
    key: _AssignmentKey
    record: _AssignmentRecord
    closed: bool = False

    def remaining_dispatch_seconds(self) -> float:
        start = self.record.dispatchable_at
        if start is None:
            return self.group.dispatch_start_lease_seconds
        return max(0.0, start + self.group.dispatch_start_lease_seconds - self.group.monotonic_clock())

    def is_live(self) -> bool:
        return (
            not self.closed
            and self.group.starting_records.get(self.key) is self.record
            and not self.group.close_requested.is_set()
            and self.remaining_dispatch_seconds() > 0
        )

    def release_to_queue_if_live(self) -> None:
        if self.closed:
            return
        if self.group.starting_records.get(self.key) is not self.record:
            self.closed = True
            return
        live = self.is_live()
        self.group.starting_records.pop(self.key, None)
        if live:
            self.group.assignment_records[self.key] = self.record
            self.group.assignment_queue.put_nowait(self.assignment)
        elif not self.group.close_requested.is_set():
            self.group.result_queue.put_nowait(task_start_timeout_result(self.assignment, datetime.now(UTC)))
        self.closed = True

    @property
    def assignment(self) -> MinerTaskWorkAssignment:
        return self.record.assignment

    def mark_started(self, validator_session_id: UUID, *, started_at: datetime | None = None) -> None:
        if started_at is None:
            started_at = datetime.now(UTC)
        self.group._finish_starting_claim(self, validator_session_id, started_at=started_at)

    def fail_before_start(self, result: PlatformOwnedTaskResult) -> bool:
        return self.group._fail_starting_claim(self, result)


@dataclass(slots=True)
class _AssignedArtifactGroup:
    artifact_id: UUID
    state: _ArtifactGroupState
    assignment_queue: asyncio.Queue[MinerTaskWorkAssignment]
    close_requested: asyncio.Event
    result_queue: asyncio.Queue[PlatformOwnedTaskResult | PlatformOwnedTaskExecution]
    assignment_records: dict[_AssignmentKey, _AssignmentRecord]
    starting_records: dict[_AssignmentKey, _AssignmentRecord]
    monotonic_clock: Callable[[], float]
    dispatch_start_lease_seconds: float = _PLATFORM_WORK_DISPATCH_START_LEASE_SECONDS
    task: asyncio.Task[None] | None = None
    dispatch_ready: bool = False
    deferred_delivery_failure: PlatformOwnedTaskResult | None = None
    service_stop: asyncio.Event = field(default_factory=asyncio.Event)
    content_hashes: set[str] = field(default_factory=set)

    @property
    def shutdown_requested(self) -> bool:
        return self.service_stop.is_set()

    def close_intake(self) -> None:
        self.state = _ArtifactGroupState.CLOSING
        self.close_requested.set()

    def put_nowait(self, assignment: MinerTaskWorkAssignment) -> bool:
        key = _assignment_key(assignment)
        if key in self.assignment_records or key in self.starting_records:
            return False
        now = self.monotonic_clock()
        state = _AssignmentState.DISPATCHABLE_QUEUED if self.dispatch_ready else _AssignmentState.STARTUP_RESERVED
        self.assignment_records[key] = _AssignmentRecord(
            assignment=assignment,
            reserved_at=now,
            state=state,
            dispatchable_at=now if self.dispatch_ready else None,
        )
        self.content_hashes.add(assignment.artifact.content_hash)
        self.assignment_queue.put_nowait(assignment)
        return True

    async def take_for_startup(self) -> MinerTaskWorkAssignment:
        return await self.assignment_queue.get()

    def take_nowait_for_startup(self) -> MinerTaskWorkAssignment:
        return self.assignment_queue.get_nowait()

    def drain_for_setup_failure(self) -> tuple[MinerTaskWorkAssignment, ...]:
        return _drain_assignment_queue(self.assignment_queue)

    def mark_dispatch_ready(self) -> None:
        if self.dispatch_ready:
            return
        self.dispatch_ready = True
        now = self.monotonic_clock()
        for record in self.assignment_records.values():
            if record.state is _AssignmentState.STARTUP_RESERVED:
                record.state = _AssignmentState.DISPATCHABLE_QUEUED
                record.dispatchable_at = now

    def claim_initial_for_dispatch(self, assignment: MinerTaskWorkAssignment) -> _ClaimedAssignment | None:
        return self._claim_for_dispatch(assignment)

    async def claim_for_dispatch(self) -> _ClaimedAssignment:
        while True:
            assignment = await self.assignment_queue.get()
            claimed = self._claim_for_dispatch(assignment)
            if claimed is not None:
                return claimed

    def claim_nowait_for_dispatch(self) -> _ClaimedAssignment:
        while True:
            assignment = self.assignment_queue.get_nowait()
            claimed = self._claim_for_dispatch(assignment)
            if claimed is not None:
                return claimed

    def fail_expired_dispatches(self, *, now: float, dispatch_start_lease_seconds: float) -> int:
        expired_starting = [
            key
            for key, record in self.starting_records.items()
            if record.dispatchable_at is not None and now - record.dispatchable_at >= dispatch_start_lease_seconds
        ]
        for key in expired_starting:
            record = self.starting_records.pop(key)
            self.result_queue.put_nowait(task_start_timeout_result(record.assignment, datetime.now(UTC)))
        expired_keys = frozenset(
            key
            for key, record in self.assignment_records.items()
            if record.state is _AssignmentState.DISPATCHABLE_QUEUED
            and record.dispatchable_at is not None
            and now - record.dispatchable_at >= dispatch_start_lease_seconds
        )
        if not expired_keys:
            return len(expired_starting)
        removed_keys = _remove_assignments_from_queue(self.assignment_queue, expired_keys)
        for key in removed_keys:
            record = self.assignment_records.pop(key)
            self.result_queue.put_nowait(task_start_timeout_result(record.assignment, datetime.now(UTC)))
        return len(removed_keys) + len(expired_starting)

    def reportable_identities(self) -> tuple[PlatformTaskAttemptIdentity, ...]:
        active_identities = tuple(
            _assignment_identity(record.assignment, session_id=record.session_id)
            for record in (*self.assignment_records.values(), *self.starting_records.values())
        )
        if self.deferred_delivery_failure is None:
            return active_identities
        return active_identities + (_result_identity(self.deferred_delivery_failure),)

    def local_inflight_count(self) -> int:
        return len(self.assignment_records) + len(self.starting_records)

    def clear_assignments(self) -> None:
        self.assignment_records.clear()
        self.starting_records.clear()
        _drain_assignment_queue(self.assignment_queue)

    def close_for_delivery_failure(self, result: PlatformOwnedTaskResult) -> None:
        self.deferred_delivery_failure = result
        self.state = _ArtifactGroupState.CLOSING
        self.close_requested.set()
        self.assignment_records.pop(_result_key(result), None)
        self._clear_not_started_assignments()

    def flush_deferred_delivery_failure_if_idle(self) -> PlatformOwnedTaskResult | None:
        if self.local_inflight_count():
            return None
        return self.pop_deferred_delivery_failure()

    def pop_deferred_delivery_failure(self) -> PlatformOwnedTaskResult | None:
        result = self.deferred_delivery_failure
        self.deferred_delivery_failure = None
        return result

    def _claim_for_dispatch(self, assignment: MinerTaskWorkAssignment) -> _ClaimedAssignment | None:
        key = _assignment_key(assignment)
        record = self.assignment_records.get(key)
        if record is None or record.state is not _AssignmentState.DISPATCHABLE_QUEUED:
            return None
        self.assignment_records.pop(key)
        self.starting_records[key] = record
        return _ClaimedAssignment(group=self, key=key, record=record)

    def _finish_starting_claim(
        self,
        claimed: _ClaimedAssignment,
        validator_session_id: UUID,
        *,
        started_at: datetime,
    ) -> None:
        if not claimed.is_live():
            raise RuntimeError("claimed assignment already closed")
        record = self.starting_records.get(claimed.key)
        if record is None:
            raise RuntimeError("claimed assignment is no longer starting")
        record.state = _AssignmentState.STARTED
        record.session_id = validator_session_id
        record.started_at = started_at
        self.assignment_records[claimed.key] = record
        self.starting_records.pop(claimed.key, None)
        claimed.closed = True

    def _fail_starting_claim(self, claimed: _ClaimedAssignment, result: PlatformOwnedTaskResult) -> bool:
        if claimed.closed:
            return False
        if self.starting_records.get(claimed.key) is not claimed.record:
            claimed.closed = True
            return False
        self.result_queue.put_nowait(result)
        self.starting_records.pop(claimed.key, None)
        claimed.closed = True
        return True

    def _clear_not_started_assignments(self) -> None:
        self.starting_records.clear()
        self.assignment_records = {
            key: record for key, record in self.assignment_records.items() if record.state is _AssignmentState.STARTED
        }
        _drain_assignment_queue(self.assignment_queue)


class _DurableResultQueue(asyncio.Queue[PlatformOwnedTaskExecution | PlatformOwnedTaskResult]):
    def __init__(self, persist: Callable[[PlatformOwnedTaskExecution | PlatformOwnedTaskResult], None]) -> None:
        super().__init__()
        self._persist = persist

    def put_nowait(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
        self._persist(item)
        super().put_nowait(item)


_WORK_REQUEST_INTERVAL_SECONDS = 10.0
_ATTEMPT_CONTACT_INTERVAL_SECONDS = 30.0


class PlatformWorkWorker:
    worker_name = "validator-platform-work-worker"

    def __init__(
        self,
        *,
        platform: PlatformPort,
        execute_artifact_assignments: ArtifactAssignmentExecutor,
        score_execution_by_model: Mapping[str, ScoringExecutor] | None = None,
        scoring_slot_config: ScoringSlotConfig | None = None,
        target_concurrency: int,
        max_active_artifacts: int,
        poll_interval_seconds: float = 1.0,
        dispatch_start_lease_seconds: float = _PLATFORM_WORK_DISPATCH_START_LEASE_SECONDS,
        monotonic_clock: Callable[[], float] = time.monotonic,
        submission_store: PendingSubmissionRecorder | None = None,
        periodic_cleanup: Callable[[frozenset[str]], None] | None = None,
        cleanup_interval_seconds: float = 600.0,
    ) -> None:
        if target_concurrency < 1:
            raise ValueError("target_concurrency must be positive")
        if max_active_artifacts < 1:
            raise ValueError("max_active_artifacts must be positive")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if dispatch_start_lease_seconds <= 0:
            raise ValueError("dispatch_start_lease_seconds must be positive")
        if cleanup_interval_seconds <= 0:
            raise ValueError("cleanup_interval_seconds must be positive")
        scoring_executors = dict(score_execution_by_model or {})
        if scoring_executors and scoring_slot_config is None:
            raise ValueError("scoring_slot_config is required when scoring executors are configured")
        if scoring_slot_config is not None:
            configured_models = frozenset(entry.model for entry in scoring_slot_config.entries)
            executor_models = frozenset(scoring_executors)
            if executor_models != configured_models:
                raise ValueError("score_execution_by_model must match scoring_slot_config entries")
        self._platform = platform
        self._submission_store = submission_store
        self._recovery: Iterator[PlatformOwnedTaskExecution | PlatformOwnedTaskResult] | None = None
        self._recovery_done = submission_store is None
        self._initial_recovery_complete = submission_store is None
        self._recovery_error: Exception | None = None
        self._durability_failed = False
        self._execute_artifact_assignments = execute_artifact_assignments
        self._score_execution_by_model = scoring_executors
        self._scoring_slot_config = scoring_slot_config
        self._target_concurrency = target_concurrency
        self._max_active_artifacts = max_active_artifacts
        self._poll_interval_seconds = poll_interval_seconds
        self._dispatch_start_lease_seconds = dispatch_start_lease_seconds
        self._monotonic_clock = monotonic_clock
        self._active_artifacts: dict[_ArtifactGroupKey, _AssignedArtifactGroup] = {}
        self._active_scoring: dict[asyncio.Task[PlatformOwnedTaskResult], _ActiveScoringRecord] = {}
        self._scoring_models_for_results_pending_submission: dict[PlatformTaskAttemptIdentity, str] = {}
        self._next_scoring_entry_index = 0
        self._pending_executions: list[PlatformOwnedTaskExecution] = []
        self._results_pending_submission: list[PlatformOwnedTaskResult] = []
        self._work_request_task: asyncio.Task[tuple[MinerTaskWorkAssignment, ...]] | None = None
        self._scoreable_execution_request_task: asyncio.Task[tuple[PlatformOwnedTaskExecution, ...]] | None = None
        self._work_poll_lock = asyncio.Lock()
        self._last_work_poll = monotonic_clock()
        self._next_task_request_at = self._last_work_poll
        self._next_scoring_request_at = self._last_work_poll
        self._periodic_cleanup = periodic_cleanup
        self._cleanup_interval_seconds = cleanup_interval_seconds
        self._next_cleanup_at = self._last_work_poll + cleanup_interval_seconds
        self._cleanup_task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop.clear()
        self._task = asyncio.create_task(self._run(), name=self.worker_name)

    async def stop(self, *, timeout: float = 5.0) -> None:
        task = self._task
        if task is None:
            return
        deadline = self._monotonic_clock() + max(timeout, 0.0)
        self._stop.set()
        self._request_all_artifact_groups_close()
        try:
            await asyncio.wait_for(task, timeout=timeout)
        finally:
            await self._cancel_periodic_cleanup_task()
            await self._cancel_scoreable_execution_request_task()
            await self._cancel_work_request_task()
            await self._cancel_scoring_tasks()
            await self._cancel_artifact_group_tasks()
            await self._flush_pending_submissions(deadline=deadline)
            self._task = None

    async def _flush_pending_submissions(self, *, deadline: float) -> None:
        try:
            self._load_recovery_batch()
        except Exception:
            logger.warning("skipping pending submission recovery load during shutdown", exc_info=True)
            return
        if self._pending_executions:
            remaining = deadline - self._monotonic_clock()
            if remaining > 0:
                try:
                    await asyncio.wait_for(self._submit_pending_executions(), timeout=remaining)
                except TimeoutError:
                    logger.warning("pending execution flush timed out during shutdown; preserved on disk for replay")
                    return
        if self._results_pending_submission:
            remaining = deadline - self._monotonic_clock()
            if remaining > 0:
                try:
                    await asyncio.wait_for(self._submit_results_pending_submission(), timeout=remaining)
                except TimeoutError:
                    logger.warning("pending result flush timed out during shutdown; preserved on disk for replay")
                    return

    @property
    def running(self) -> bool:
        task = self._task
        return bool(task is not None and not task.done())

    async def _run(self) -> None:
        heartbeat = asyncio.create_task(self._report_attempt_contacts(), name="validator-attempt-contacts")
        try:
            await self._run_work_loop()
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def _report_attempt_contacts(self) -> None:
        delay = _ATTEMPT_CONTACT_INTERVAL_SECONDS
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=delay)
                return
            except TimeoutError:
                pass
            delay = _ATTEMPT_CONTACT_INTERVAL_SECONDS - (self._monotonic_clock() - self._last_work_poll)
            if delay > 0:
                continue
            delay = _ATTEMPT_CONTACT_INTERVAL_SECONDS
            if self._work_poll_lock.locked():
                continue
            attempts = tuple(a for a in self._active_attempts() if a.validator_session_id is not None)
            if attempts:
                try:
                    # The current batch can change during recovery. Discard even a nonempty offer.
                    await self._request_platform_work(attempts, target_concurrency=1)
                except Exception:
                    logger.warning("validator attempt contact failed; will retry", exc_info=True)

    async def _run_work_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await self.run_once()
            except Exception as exc:
                logger.exception("platform work worker iteration failed")
                capture_exception(exc)
                if self._recovery_error is not None:
                    raise
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._poll_interval_seconds)
            except TimeoutError:
                continue

    def _persist_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
        if self._submission_store is None:
            return
        try:
            self._submission_store.persist_pending(item)
        except OSError:
            self._durability_failed = True
            logger.exception("pending submission could not be saved; stopping new work")

    def _load_recovery_batch(self) -> None:
        if self._recovery_error is not None:
            raise RuntimeError("pending submission recovery requires repair") from self._recovery_error
        if self._pending_executions or self._results_pending_submission:
            return
        if self._recovery_done:
            return
        if self._recovery is None:
            assert self._submission_store is not None
            self._recovery = self._submission_store.pending_submissions()
        for _ in range(100):
            try:
                item = next(self._recovery)
            except StopIteration:
                self._recovery_done = True
                return
            except Exception as exc:
                self._recovery_error = exc
                raise
            if isinstance(item, PlatformOwnedTaskExecution):
                self._pending_executions.append(item)
            else:
                self._results_pending_submission.append(item)

    def _acknowledge_pending(self, item: PlatformOwnedTaskExecution | PlatformOwnedTaskResult) -> None:
        if self._submission_store is not None:
            self._submission_store.acknowledge_pending(item)

    async def run_once(self) -> None:
        self._load_recovery_batch()
        self._collect_artifact_group_results()
        self._collect_scoring_results()
        self._fail_expired_dispatchable_assignments()
        self._collect_artifact_group_results()
        self._collect_closed_artifact_groups()
        self._collect_periodic_cleanup()
        self._maybe_start_periodic_cleanup()
        if self._pending_executions:
            if not await self._submit_pending_executions():
                return
        if self._results_pending_submission:
            if not await self._submit_results_pending_submission():
                return
        if not self._recovery_done:
            return
        self._initial_recovery_complete = True
        if self._durability_failed:
            # Successfully acknowledged live output can resume work; pending output must stay recoverable.
            if self._pending_executions or self._results_pending_submission:
                return
            self._durability_failed = False
        if self._stop.is_set():
            return
        self._consume_completed_scoreable_execution_request()
        if self._scoreable_execution_request_task is None and self._monotonic_clock() >= self._next_scoring_request_at:
            self._start_scoreable_execution_request()
        refilled_artifact_ids = self._consume_completed_work_request()
        self._request_idle_artifact_groups_close(refilled_artifact_ids)
        free_slots = self._target_concurrency - self._local_inflight_count()
        if free_slots <= 0:
            return
        if not self._can_request_platform_work():
            return
        if self._monotonic_clock() < self._next_task_request_at:
            return
        if self._work_request_task is None and not self._work_poll_lock.locked():
            self._start_work_request()

    def _start_work_request(self) -> None:
        self._next_task_request_at = self._monotonic_clock() + _WORK_REQUEST_INTERVAL_SECONDS
        active_attempts = self._active_attempts()
        self._work_request_task = asyncio.create_task(
            self._request_platform_work(active_attempts, target_concurrency=self._target_concurrency),
            name="validator-platform-work-request",
        )

    async def _request_platform_work(
        self, active_attempts: tuple[PlatformTaskAttemptIdentity, ...], *, target_concurrency: int,
    ) -> tuple[MinerTaskWorkAssignment, ...]:
        async with self._work_poll_lock:
            self._last_work_poll = self._monotonic_clock()
            # Bound a stalled read while local work needs contact. Idle intake keeps its normal timeout.
            timeout = _ATTEMPT_CONTACT_INTERVAL_SECONDS if active_attempts or self._local_inflight_count() else None
            async with asyncio.timeout(timeout):
                if not self._initial_recovery_complete:
                    return await self._platform.request_miner_task_work(
                        target_concurrency=target_concurrency,
                        max_active_artifacts=self._max_active_artifacts,
                        active_attempts=active_attempts,
                        register_owner=False,
                    )
                return await self._platform.request_miner_task_work(
                    target_concurrency=target_concurrency,
                    max_active_artifacts=self._max_active_artifacts,
                    active_attempts=active_attempts,
                )

    def _consume_completed_work_request(self) -> set[_ArtifactGroupKey]:
        task = self._work_request_task
        if task is None or not task.done():
            return set()
        self._work_request_task = None
        try:
            assignments = task.result()
        except Exception as exc:
            logger.warning("platform work request failed; will retry", exc_info=exc)
            return set()
        free_slots = self._target_concurrency - self._local_inflight_count()
        if free_slots <= 0:
            return set()
        return self._enqueue_assignments(assignments[:free_slots])

    async def _cancel_work_request_task(self) -> None:
        task = self._work_request_task
        if task is None or task.done():
            self._work_request_task = None
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._work_request_task = None

    def _active_content_hashes(self) -> frozenset[str]:
        hashes: set[str] = set()
        for group in self._active_artifacts.values():
            hashes.update(group.content_hashes)
        return frozenset(hashes)

    def _collect_periodic_cleanup(self) -> None:
        task = self._cleanup_task
        if task is None or not task.done():
            return
        self._cleanup_task = None
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("periodic validator cleanup failed", exc_info=exc)

    def _maybe_start_periodic_cleanup(self) -> None:
        if self._stop.is_set() or self._periodic_cleanup is None or self._cleanup_task is not None:
            return
        now = self._monotonic_clock()
        if now < self._next_cleanup_at:
            return
        self._next_cleanup_at = now + self._cleanup_interval_seconds
        active_hashes = self._active_content_hashes()
        self._cleanup_task = asyncio.create_task(
            asyncio.to_thread(self._periodic_cleanup, active_hashes),
            name="validator-periodic-cleanup",
        )

    async def _cancel_periodic_cleanup_task(self) -> None:
        task = self._cleanup_task
        if task is None or task.done():
            self._cleanup_task = None
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._cleanup_task = None

    def _start_scoreable_execution_request(self) -> None:
        if not self._score_execution_by_model or self._scoring_slot_config is None:
            return
        remaining_slots = self._remaining_scoring_slots()
        if remaining_slots <= 0:
            return
        self._next_scoring_request_at = self._monotonic_clock() + _WORK_REQUEST_INTERVAL_SECONDS
        self._scoreable_execution_request_task = asyncio.create_task(
            self._request_scoreable_executions(limit=remaining_slots),
            name="validator-platform-scoreable-execution-request",
        )

    async def _request_scoreable_executions(self, *, limit: int) -> tuple[PlatformOwnedTaskExecution, ...]:
        request_scoreable = self._platform.request_scoreable_miner_task_work_executions
        return await asyncio.to_thread(
            request_scoreable,
            limit=limit,
            active_scoring=self._active_scoring_attempts(),
        )

    def _consume_completed_scoreable_execution_request(self) -> None:
        task = self._scoreable_execution_request_task
        if task is None or not task.done():
            return
        self._scoreable_execution_request_task = None
        try:
            executions = task.result()
        except Exception as exc:
            logger.warning("platform scoreable execution request failed; will retry", exc_info=exc)
            return
        self._start_scoring_executions(executions)

    async def _cancel_scoreable_execution_request_task(self) -> None:
        task = self._scoreable_execution_request_task
        if task is None or task.done():
            self._scoreable_execution_request_task = None
            return
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self._scoreable_execution_request_task = None

    def _enqueue_assignments(
        self,
        assignments: Sequence[MinerTaskWorkAssignment],
    ) -> set[_ArtifactGroupKey]:
        refilled_group_keys: set[_ArtifactGroupKey] = set()
        for group_key, artifact_assignments in _group_assignments_by_batch_artifact(assignments):
            existing = self._active_artifacts.get(group_key)
            if existing is not None:
                if existing.state is _ArtifactGroupState.OPEN:
                    if self._enqueue_into_group(existing, artifact_assignments):
                        refilled_group_keys.add(group_key)
                continue

            if self._active_artifact_capacity_count() >= self._max_active_artifacts:
                continue

            _batch_id, artifact_id = group_key
            group = self._start_artifact_group(group_key, artifact_id)
            if self._enqueue_into_group(group, artifact_assignments):
                refilled_group_keys.add(group_key)
        return refilled_group_keys

    def _start_artifact_group(
        self,
        group_key: _ArtifactGroupKey,
        artifact_id: UUID,
    ) -> _AssignedArtifactGroup:
        assignment_queue: asyncio.Queue[MinerTaskWorkAssignment] = asyncio.Queue()
        close_requested = asyncio.Event()
        result_queue: asyncio.Queue[PlatformOwnedTaskResult | PlatformOwnedTaskExecution] = _DurableResultQueue(
            self._persist_pending
        )

        group = _AssignedArtifactGroup(
            artifact_id=artifact_id,
            state=_ArtifactGroupState.OPEN,
            assignment_queue=assignment_queue,
            close_requested=close_requested,
            result_queue=result_queue,
            assignment_records={},
            starting_records={},
            monotonic_clock=self._monotonic_clock,
            dispatch_start_lease_seconds=self._dispatch_start_lease_seconds,
            service_stop=self._stop,
        )
        group.task = asyncio.create_task(
            self._execute_artifact_assignments(
                artifact_id,
                group,
                close_requested,
                result_queue,
            ),
            name=f"platform-work-artifact-{artifact_id}",
        )
        self._active_artifacts[group_key] = group
        return group

    def _enqueue_into_group(
        self,
        group: _AssignedArtifactGroup,
        assignments: Sequence[MinerTaskWorkAssignment],
    ) -> bool:
        enqueued = False
        for assignment in assignments:
            enqueued = group.put_nowait(assignment) or enqueued
        return enqueued

    def _can_request_platform_work(self) -> bool:
        if any(group.state is _ArtifactGroupState.OPEN for group in self._active_artifacts.values()):
            return True
        return self._active_artifact_capacity_count() < self._max_active_artifacts

    def _request_idle_artifact_groups_close(self, refilled_group_keys: set[_ArtifactGroupKey]) -> None:
        for group_key, group in tuple(self._active_artifacts.items()):
            if group.state is not _ArtifactGroupState.OPEN:
                continue
            if group.local_inflight_count():
                continue
            if group_key in refilled_group_keys:
                continue
            group.state = _ArtifactGroupState.CLOSING
            group.close_requested.set()

    def _fail_expired_dispatchable_assignments(self) -> None:
        now = self._monotonic_clock()
        for group_key, group in tuple(self._active_artifacts.items()):
            if group.state is not _ArtifactGroupState.OPEN:
                continue
            if group.task is not None and group.task.done():
                continue
            removed_count = group.fail_expired_dispatches(
                now=now,
                dispatch_start_lease_seconds=self._dispatch_start_lease_seconds,
            )
            if removed_count:
                logger.warning(
                    "validator task-start waiting limit exhausted",
                    extra={
                        "batch_id": str(group_key[0]),
                        "artifact_id": str(group_key[1]),
                        "assignment_count": removed_count,
                        "dispatch_start_lease_seconds": self._dispatch_start_lease_seconds,
                    },
                )

    def _request_all_artifact_groups_close(self) -> None:
        for group in self._active_artifacts.values():
            group.state = _ArtifactGroupState.CLOSING
            group.close_requested.set()

    async def _cancel_artifact_group_tasks(self) -> None:
        self._collect_artifact_group_results()
        tasks = tuple(
            group.task for group in self._active_artifacts.values() if group.task is not None and not group.task.done()
        )
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._collect_artifact_group_results()
        self._active_artifacts.clear()

    async def _cancel_scoring_tasks(self) -> None:
        self._collect_scoring_results()
        tasks = tuple(task for task in self._active_scoring if not task.done())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._collect_scoring_results()
        self._active_scoring.clear()

    def _collect_artifact_group_results(self) -> None:
        for group in tuple(self._active_artifacts.values()):
            self._collect_results_for_group(group)

    def _collect_results_for_group(self, group: _AssignedArtifactGroup) -> None:
        while True:
            try:
                event = group.result_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(event, PlatformOwnedTaskExecution):
                group.assignment_records.pop(_execution_key(event), None)
                self._pending_executions.append(event)
                continue
            result = event
            if _is_delivery_failure_result(result):
                group.close_for_delivery_failure(result)
                continue
            key = _result_key(result)
            group.assignment_records.pop(key, None)
            self._results_pending_submission.append(result)
        deferred_delivery_failure = group.flush_deferred_delivery_failure_if_idle()
        if deferred_delivery_failure is not None:
            self._results_pending_submission.append(deferred_delivery_failure)

    def _collect_closed_artifact_groups(self) -> None:
        for group_key, group in tuple(self._active_artifacts.items()):
            if group.task is None or not group.task.done():
                continue
            self._collect_results_for_group(group)
            try:
                group.task.result()
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.exception(
                    "platform artifact assignment executor failed",
                    extra={
                        "batch_id": str(group_key[0]),
                        "artifact_id": str(group_key[1]),
                    },
                )
                capture_exception(exc)
            local_inflight_count = group.local_inflight_count()
            if local_inflight_count:
                logger.warning(
                    "clearing platform artifact assignments after executor closed",
                    extra={
                        "batch_id": str(group_key[0]),
                        "artifact_id": str(group_key[1]),
                        "assignment_count": local_inflight_count,
                    },
                )
                group.clear_assignments()
                deferred_delivery_failure = group.pop_deferred_delivery_failure()
                if deferred_delivery_failure is not None:
                    self._results_pending_submission.append(deferred_delivery_failure)
            del self._active_artifacts[group_key]

    async def _submit_pending_executions(self) -> bool:
        try:
            acknowledgements = await asyncio.to_thread(
                self._platform.submit_miner_task_work_executions,
                tuple(self._pending_executions),
            )
        except Exception as exc:
            logger.warning("platform execution submission failed; will retry", exc_info=exc)
            return False

        for ack in acknowledgements:
            if ack.outcome == "rejected":
                logger.warning(
                    "platform rejected miner task execution",
                    extra={
                        "batch_id": str(ack.batch_id),
                        "artifact_id": str(ack.artifact_id),
                        "task_id": str(ack.task_id),
                        "attempt_number": ack.attempt_number,
                        "reason_code": ack.reason_code,
                        "reason": ack.reason,
                    },
                )

        acknowledged = {(ack.batch_id, ack.artifact_id, ack.task_id, ack.attempt_number) for ack in acknowledgements}
        try:
            for item in self._pending_executions:
                if (item.batch_id, item.artifact_id, item.task_id, item.attempt_number) in acknowledged:
                    self._acknowledge_pending(item)
        except OSError:
            logger.exception("could not acknowledge durable pending submission; will replay")
            return False
        self._pending_executions = [
            execution
            for execution in self._pending_executions
            if (
                execution.batch_id,
                execution.artifact_id,
                execution.task_id,
                execution.attempt_number,
            )
            not in acknowledged
        ]
        return not self._pending_executions

    def _start_scoring_executions(self, executions: Sequence[PlatformOwnedTaskExecution]) -> None:
        if not self._score_execution_by_model or self._scoring_slot_config is None:
            return
        active_keys = set(self._active_scoring_attempts())
        for execution in executions:
            identity = _execution_identity(execution)
            if identity in active_keys:
                continue
            entry = self._next_scoring_entry_with_slot()
            if entry is None:
                break
            score_execution = self._score_execution_by_model[entry.model]
            task = asyncio.create_task(
                score_execution(execution),
                name=f"validator-platform-work-score-{execution.task_id}",
            )
            self._active_scoring[task] = _ActiveScoringRecord(identity=identity, model=entry.model)
            active_keys.add(identity)

    def _collect_scoring_results(self) -> None:
        for task in tuple(self._active_scoring):
            if not task.done():
                continue
            record = self._active_scoring.pop(task)
            if task.cancelled():
                continue
            try:
                result = task.result()
            except Exception as exc:
                logger.warning("platform scoreable execution scoring failed; will retry", exc_info=exc)
                continue
            self._persist_pending(result)
            self._results_pending_submission.append(result)
            self._scoring_models_for_results_pending_submission[_result_identity(result)] = record.model

    async def _submit_results_pending_submission(self) -> bool:
        try:
            acknowledgements = await asyncio.to_thread(
                self._platform.submit_miner_task_work_results,
                tuple(self._results_pending_submission),
            )
        except Exception as exc:
            logger.warning("platform result submission failed; will retry", exc_info=exc)
            return False

        for ack in acknowledgements:
            if ack.outcome == "rejected":
                logger.warning(
                    "platform rejected miner task result",
                    extra={
                        "batch_id": str(ack.batch_id),
                        "artifact_id": str(ack.artifact_id),
                        "task_id": str(ack.task_id),
                        "attempt_number": ack.attempt_number,
                        "reason_code": ack.reason_code,
                        "reason": ack.reason,
                    },
                )

        acknowledged = {(ack.batch_id, ack.artifact_id, ack.task_id, ack.attempt_number) for ack in acknowledgements}
        try:
            for item in self._results_pending_submission:
                if (item.batch_id, item.artifact_id, item.task_id, item.attempt_number) in acknowledged:
                    self._acknowledge_pending(item)
        except OSError:
            logger.exception("could not acknowledge durable pending submission; will replay")
            return False
        for result in self._results_pending_submission:
            if (result.batch_id, result.artifact_id, result.task_id, result.attempt_number) in acknowledged:
                self._scoring_models_for_results_pending_submission.pop(_result_identity(result), None)
        self._results_pending_submission = [
            result
            for result in self._results_pending_submission
            if (result.batch_id, result.artifact_id, result.task_id, result.attempt_number) not in acknowledged
        ]
        return not self._results_pending_submission

    def _active_attempts(self) -> tuple[PlatformTaskAttemptIdentity, ...]:
        pending_submission_attempts = tuple(
            PlatformTaskAttemptIdentity(
                batch_id=execution.batch_id,
                artifact_id=execution.artifact_id,
                task_id=execution.task_id,
                attempt_number=execution.attempt_number,
                validator_session_id=execution.validator_session_id,
            )
            for execution in self._pending_executions
        ) + tuple(
            PlatformTaskAttemptIdentity(
                batch_id=result.batch_id,
                artifact_id=result.artifact_id,
                task_id=result.task_id,
                attempt_number=result.attempt_number,
                validator_session_id=result.terminal_attempt.validator_session_id,
            )
            for result in self._results_pending_submission
            if not _is_successful_task_result(result)
        )
        active = tuple(
            identity for group in self._active_artifacts.values() for identity in group.reportable_identities()
        )
        return active + pending_submission_attempts

    def _remaining_scoring_slots(self) -> int:
        if self._scoring_slot_config is None:
            return 0
        counts = self._scoring_counts_by_model()
        return sum(max(entry.slot_limit - counts.get(entry.model, 0), 0) for entry in self._scoring_slot_config.entries)

    def _next_scoring_entry_with_slot(self) -> ScoringSlotConfigEntry | None:
        if self._scoring_slot_config is None:
            return None
        entries = self._scoring_slot_config.entries
        counts = self._scoring_counts_by_model()
        for offset in range(len(entries)):
            entry_index = (self._next_scoring_entry_index + offset) % len(entries)
            entry = entries[entry_index]
            if counts.get(entry.model, 0) >= entry.slot_limit:
                continue
            self._next_scoring_entry_index = (entry_index + 1) % len(entries)
            return entry
        return None

    def _scoring_counts_by_model(self) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for record in self._active_scoring.values():
            counts[record.model] += 1
        for model in self._scoring_models_for_results_pending_submission.values():
            counts[model] += 1
        return dict(counts)

    def _active_scoring_attempts(self) -> tuple[PlatformTaskAttemptIdentity, ...]:
        return tuple(record.identity for record in self._active_scoring.values()) + tuple(
            self._scoring_models_for_results_pending_submission
        )

    def _local_inflight_count(self) -> int:
        pending_terminal_results = sum(
            1 for result in self._results_pending_submission if not _is_successful_task_result(result)
        )
        return (
            sum(group.local_inflight_count() for group in self._active_artifacts.values())
            + len(self._pending_executions)
            + pending_terminal_results
        )

    def _active_artifact_capacity_count(self) -> int:
        return sum(
            1
            for group in self._active_artifacts.values()
            if group.state is _ArtifactGroupState.OPEN
            or group.local_inflight_count()
            or (group.task is not None and not group.task.done())
        )


def _group_assignments_by_batch_artifact(
    assignments: Sequence[MinerTaskWorkAssignment],
) -> tuple[tuple[_ArtifactGroupKey, tuple[MinerTaskWorkAssignment, ...]], ...]:
    grouped: dict[_ArtifactGroupKey, list[MinerTaskWorkAssignment]] = defaultdict(list)
    for assignment in assignments:
        grouped[(assignment.batch_id, assignment.artifact.artifact_id)].append(assignment)
    return tuple((group_key, tuple(items)) for group_key, items in grouped.items())


def _assignment_key(assignment: MinerTaskWorkAssignment) -> _AssignmentKey:
    return (
        assignment.batch_id,
        assignment.artifact.artifact_id,
        assignment.task.task_id,
        assignment.attempt_number,
    )


def _assignment_identity(
    assignment: MinerTaskWorkAssignment,
    *,
    session_id: UUID | None,
) -> PlatformTaskAttemptIdentity:
    return PlatformTaskAttemptIdentity(
        batch_id=assignment.batch_id,
        artifact_id=assignment.artifact.artifact_id,
        task_id=assignment.task.task_id,
        attempt_number=assignment.attempt_number,
        validator_session_id=session_id,
    )


def _result_identity(result: PlatformOwnedTaskResult) -> PlatformTaskAttemptIdentity:
    return PlatformTaskAttemptIdentity(
        batch_id=result.batch_id,
        artifact_id=result.artifact_id,
        task_id=result.task_id,
        attempt_number=result.attempt_number,
        validator_session_id=result.terminal_attempt.validator_session_id,
    )


def _execution_identity(execution: PlatformOwnedTaskExecution) -> PlatformTaskAttemptIdentity:
    return PlatformTaskAttemptIdentity(
        batch_id=execution.batch_id,
        artifact_id=execution.artifact_id,
        task_id=execution.task_id,
        attempt_number=execution.attempt_number,
        validator_session_id=execution.validator_session_id,
    )


def _drain_assignment_queue(
    assignment_queue: asyncio.Queue[MinerTaskWorkAssignment],
    removed_keys: frozenset[_AssignmentKey] | None = None,
) -> tuple[MinerTaskWorkAssignment, ...]:
    assignments: list[MinerTaskWorkAssignment] = []
    while True:
        try:
            assignment = assignment_queue.get_nowait()
        except asyncio.QueueEmpty:
            return tuple(assignments)
        if removed_keys is None or _assignment_key(assignment) in removed_keys:
            assignments.append(assignment)


def _remove_assignments_from_queue(
    assignment_queue: asyncio.Queue[MinerTaskWorkAssignment],
    removed_keys: frozenset[_AssignmentKey],
) -> frozenset[_AssignmentKey]:
    removed: set[_AssignmentKey] = set()
    retained: list[MinerTaskWorkAssignment] = []
    while True:
        try:
            assignment = assignment_queue.get_nowait()
        except asyncio.QueueEmpty:
            break
        key = _assignment_key(assignment)
        if key in removed_keys:
            removed.add(key)
        else:
            retained.append(assignment)
    for assignment in retained:
        assignment_queue.put_nowait(assignment)
    return frozenset(removed)


def _result_key(result: PlatformOwnedTaskResult) -> _AssignmentKey:
    return (
        result.batch_id,
        result.artifact_id,
        result.task_id,
        result.attempt_number,
    )


def _execution_key(execution: PlatformOwnedTaskExecution) -> _AssignmentKey:
    return (
        execution.batch_id,
        execution.artifact_id,
        execution.task_id,
        execution.attempt_number,
    )


def _is_delivery_failure_result(result: PlatformOwnedTaskResult) -> bool:
    return result.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.DELIVERY_FAILURE


def _is_successful_task_result(result: PlatformOwnedTaskResult) -> bool:
    return (
        result.result is not None
        and result.result.run.response is not None
        and result.terminal_attempt.terminal_effect is MinerTaskAttemptTerminalEffect.TASK_RESULT
    )


__all__ = [
    "ArtifactAssignmentExecutor",
    "PlatformWorkWorker",
    "ScoringExecutor",
    "ScoringSlotConfig",
    "ScoringSlotConfigEntry",
]
