"""Protect fixed slots, reservation deadlines and partial acceptance."""

from __future__ import annotations

import asyncio
import random
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from public.packages.commons.tests.miner_task_generation.candidate_fixtures import (
    FakeAuthor,
    FakeRunner,
    reference,
)

from harnyx_commons.miner_task_generation import MinerTaskDatasetBuilder, MinerTaskDatasetRequest
from harnyx_commons.miner_task_generation.contracts import BatchTerminalGenerationError
from harnyx_commons.miner_task_generation.dataset_builder import UnderfilledDatasetError

pytestmark = pytest.mark.anyio("asyncio")


def request(count=2):
    return MinerTaskDatasetRequest(batch_id=uuid4(), created_at=datetime.now(UTC), minimum_task_total=count)


def builder(author=None, runner=None, **kwargs):
    return MinerTaskDatasetBuilder(
        author=author or FakeAuthor(), runner=runner or FakeRunner(), render_reference=reference, **kwargs
    )


async def test_one_fresh_context_per_slot_and_fixed_mode_draws():
    author = FakeAuthor()
    result = await builder(author, rng=random.Random(1)).build_with_result(request(8))  # noqa: S311
    assert len(result.candidates) == 8 and len(result.finalized_tasks) == 8
    assert len({key for key, _, _ in author.sessions}) == 8
    assert {mode for _, mode, _ in author.sessions} == {"structured", "plain_text"}
    assert all(len(item.cycles) == 1 for item in result.candidates)


async def test_expired_reservation_never_starts_author():
    author = FakeAuthor()
    result = await builder(author).build_with_result(
        request(1).model_copy(update={"created_at": datetime.now(UTC) - timedelta(hours=3)})
    )
    assert not author.sessions and not result.finalized_tasks
    assert result.candidates[0].error_type == "TimeoutError"


async def test_nonqualifying_slot_is_not_replaced_and_build_reports_underfill():
    author = FakeAuthor(status="exhausted")
    with pytest.raises(UnderfilledDatasetError) as caught:
        await builder(author).build(request(2))
    assert len(author.sessions) == 2 and len(caught.value.result.candidates) == 2


async def test_completed_slot_is_accepted_before_shared_peer_fault_and_peers_drain():
    accepted = asyncio.Event()
    drained = []

    class Author(FakeAuthor):
        async def run(self, **kwargs):
            slot = int(kwargs["session"].task_id.rsplit(":", 1)[1])
            if slot == 0:
                return await super().run(**kwargs)
            await accepted.wait()
            if slot == 1:
                raise BatchTerminalGenerationError("provider_auth", "bad credentials", stage="question_generation")
            try:
                await asyncio.Event().wait()
            finally:
                drained.append(slot)

    async def accept(slot, finalized):
        assert slot == 0
        accepted.set()

    from harnyx_commons.miner_task_generation import BatchGenerationResult

    outcome = BatchGenerationResult(target_count=3)
    with pytest.raises(BatchTerminalGenerationError):
        await builder(Author()).build_with_result(request(3), outcome=outcome, on_finalized_task=accept)
    assert len(outcome.finalized_tasks) == 1 and drained == [2]


async def test_candidate_writes_reserved_original_bytes_for_publication_only():
    class FileAuthor(FakeAuthor):
        async def run(self, **kwargs):
            session = kwargs["session"]
            def write(view):
                view[:] = b"\x00\xff"

            await session.input_buffers.produce([(" 자료.bin ", 2, write)])
            return await super().run(**kwargs)

    seen = []

    async def publish(slot, finalized):
        seen.append(finalized.inputs)
        assert "inputs" not in finalized.model_dump(mode="json")

    result = await builder(FileAuthor()).build_with_result(request(1), on_finalized_task=publish)
    assert seen == [((" 자료.bin ", b"\x00\xff"),)]
    assert not result.finalized_tasks[0].inputs


async def test_peer_waits_before_allocating_and_recovers_budget_after_cancel():
    from harnyx_commons.miner_task_generation.input_buffers import CandidateInputBuffers, GenerationInputBudget

    budget = GenerationInputBudget(3000)
    first, other = CandidateInputBuffers(budget), CandidateInputBuffers(budget)
    writes = []
    spec = [("x", 16, lambda view: writes.append(len(view)))]
    await first.produce(spec)
    waiting = asyncio.create_task(other.produce(spec))
    await asyncio.sleep(0)
    assert not waiting.done() and writes == [16]
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    first.close()
    await other.produce(spec)
    other.close()
    assert budget.available == budget.capacity and writes == [16, 16]


@pytest.mark.parametrize("rejected", [True, False])
async def test_failed_publication_releases_inputs_before_peer_uses_budget(rejected):
    import weakref

    from harnyx_commons.miner_task_generation.contracts import FinalizedTaskRejectedError
    from harnyx_commons.miner_task_generation.input_buffers import GenerationInputBudget

    prior = []
    first_publishing = asyncio.Event()
    peer_waiting = asyncio.Event()

    class Author(FakeAuthor):
        async def run(self, **kwargs):
            if first_publishing.is_set():
                peer_waiting.set()
            await kwargs["session"].input_buffers.produce([("file", 32768, lambda view: None)])
            return await super().run(**kwargs)

    shared = builder(Author())
    shared._input_budget = GenerationInputBudget(68000)  # One file can be produced at a time.
    error_type = FinalizedTaskRejectedError if rejected else OSError

    async def fail(slot, finalized):
        prior.append(weakref.ref(finalized))
        first_publishing.set()
        await asyncio.wait_for(peer_waiting.wait(), 2)
        try:
            raise ValueError("publication failed")
        except ValueError as exc:
            raise error_type("reservation expired") from exc

    async def accept(slot, finalized):
        assert prior[0]() is None
        assert len(finalized.inputs[0][1]) == 32768

    first = asyncio.create_task(shared.build_with_result(request(1), on_finalized_task=fail))
    await asyncio.wait_for(first_publishing.wait(), 2)
    second = asyncio.create_task(shared.build_with_result(request(1), on_finalized_task=accept))
    with pytest.raises(error_type, match="reservation expired") as failure:
        await first
    await second
    assert isinstance(failure.value.__cause__, ValueError)


async def test_writer_failure_releases_allocated_bytes_while_error_is_retained(monkeypatch):
    import weakref

    from harnyx_commons.miner_task_generation import input_buffers

    class TrackedBytes(bytearray):
        pass

    monkeypatch.setattr(input_buffers, "bytearray", TrackedBytes, raising=False)
    budget = input_buffers.GenerationInputBudget(68000)
    allocated = []

    def fail(view):
        allocated.append(weakref.ref(view.obj))
        try:
            raise OSError("writer failed")
        except OSError as cause:
            raise ValueError("invalid generated file") from cause

    with pytest.raises(ValueError) as failure:
        await input_buffers.CandidateInputBuffers(budget).produce([("x", 32768, fail)])
    assert isinstance(failure.value.__cause__, OSError)
    assert allocated[0]() is None
    assert budget.available == budget.capacity


async def test_waiting_candidate_reserves_only_once():
    from harnyx_commons.miner_task_generation.input_buffers import CandidateInputBuffers, GenerationInputBudget

    budget = GenerationInputBudget(3000)
    owner, candidate = CandidateInputBuffers(budget), CandidateInputBuffers(budget)
    spec = [("x", 16, lambda view: None)]
    await owner.produce(spec)
    pending = asyncio.create_task(candidate.produce(spec))
    await asyncio.sleep(0)
    try:
        with pytest.raises(RuntimeError, match="already reserved"):
            await asyncio.wait_for(candidate.produce(spec), 1)
    finally:
        owner.close()
    await pending
    candidate.close()
    assert budget.available == budget.capacity
