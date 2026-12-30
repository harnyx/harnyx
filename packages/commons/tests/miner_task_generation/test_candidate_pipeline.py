"""Prevent unsupported, untested or replayed challenges from authorizing publication."""

from __future__ import annotations

import asyncio
import json
import logging

import pytest
from public.packages.commons.tests.miner_task_generation.candidate_fixtures import (
    FakeAuthor,
    FakeRunner,
    draft,
    reference,
    run,
)

from harnyx_commons.miner_task_fast_scoring import FastJudgeAssessment
from harnyx_commons.miner_task_generation.candidate_pipeline import (
    SOLVER_MISS_F1,
    CandidatePipeline,
    settle_pair,
)
from harnyx_commons.miner_task_generation.prompts import author_prompt

pytestmark = pytest.mark.anyio("asyncio")


@pytest.mark.parametrize("structured", [False, True])
async def test_one_third_f1_boundary_and_public_solver_blindness(structured):
    author, runner = FakeAuthor(structured=structured), FakeRunner()
    result = await run(author, runner)
    assert result.finalized is not None and len(result.cycles) == 1
    assert set(result.cycles[0].f1_scores.values()) == {0.333333}
    assert (
        author.feedback[0].record.solver_results["solver"].provider_responses[0]["response"]["text"] == "full evidence"
    )
    assert runner.assessment_pair.is_set()
    assert len(result.reference_consistency_assessments) == len(runner.reference_calls) == 1
    for _, message in runner.calls:
        public = json.loads(message) if structured else {"question": message}
        assert set(public) == ({"question", "output_schema"} if structured else {"question"})
        assert "Verified deciding passage" not in message


async def test_concurrent_duplicate_round_runs_paid_pair_only_once():
    author, runner = FakeAuthor(duplicate=True), FakeRunner()
    result = await run(author, runner)
    assert result.finalized and len(runner.calls) == 2 and len(result.cycles) == 1


@pytest.mark.parametrize(
    "status,changed,expected",
    [
        ("exhausted", False, "exhausted"),
        ("error", False, "operational_failure"),
    ],
)
async def test_terminal_outcomes_do_not_publish_unqualified_drafts(status, changed, expected):
    result = await run(FakeAuthor(status=status, changed=changed))
    assert result.finalized is None and result.status == expected
    assert result.author_declaration is not None


async def test_solver_success_before_final_round_prevents_publication():
    result = await run(runner=FakeRunner(expected=2))
    assert result.finalized is None and result.error_type == "not_paired_miss"


async def test_provider_error_retains_partial_cycle_without_zero_grade():
    result = await run(runner=FakeRunner(failure=RuntimeError("provider failed")))
    assert result.status == "operational_failure" and result.finalized is None
    assert result.cycles[0].f1_scores == {}


async def test_sixth_round_is_a_contract_error_without_sixth_pair():
    runner = FakeRunner(expected=2)
    result = await run(FakeAuthor(rounds=6), runner)
    assert result.error_type == "ValueError" and len(result.cycles) == 5 and len(runner.calls) == 10


async def test_five_round_exhaustion_retains_every_challenge_without_rerolls():
    result = await run(FakeAuthor(rounds=5, status="exhausted"), FakeRunner(expected=2))
    assert result.status == "exhausted" and len(result.cycles) == 5 and result.finalized is None


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize(
    "successful_roles,saved",
    [((), 300), (("solver",), 200), (("grounded_solver",), 200), (("solver", "grounded_solver"), 100)],
)
async def test_fifth_round_retains_final_draft_with_timeout_from_its_scores(structured, successful_roles, saved):
    """Earlier versions' scores must never assign the final task's execution limit."""

    class RoundRunner(FakeRunner):
        async def assess(self, draft, result, session, deadline):
            correct = session.cycle < 5 or result.answer in successful_roles
            return FastJudgeAssessment.model_validate(
                {
                    "expected_components": [
                        {"component_id": "item", "status": "correct" if correct else "incorrect_attempted"}
                    ],
                    "excessive_components": [],
                }
            )

    author, runner = FakeAuthor(structured=structured, rounds=5), RoundRunner()
    result = await run(author, runner)
    assert result.finalized is not None
    assert result.finalized.task.timeout_seconds == saved
    assert result.finalized.task.effective_timeout_seconds() == saved * 0.7
    assert result.finalized.task.query.text == "Revised question for round 5"
    assert len(result.cycles) == 5 and len(runner.calls) == 10
    assert author.feedback[-1].must_revise is False and author.feedback[-1].rounds_remaining == 0
    assert len(runner.reference_calls) == 1


async def test_paired_miss_stops_development_before_another_paid_round():
    runner = FakeRunner()
    result = await run(FakeAuthor(rounds=2), runner)
    assert result.finalized is None and result.error_type == "ValueError"
    assert len(runner.calls) == 2 and len(result.cycles) == 1


async def test_failed_pair_cancels_running_peer_and_retains_completed_result():
    """A provider fault must stop paid peer work instead of waiting for its deadline."""
    waiting = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocked():
        waiting.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    async def failure():
        await waiting.wait()
        raise RuntimeError("provider failed")

    async def success():
        return "retained"

    completed = {}
    tasks = {
        "blocked": asyncio.create_task(blocked()),
        "failed": asyncio.create_task(failure()),
        "success": asyncio.create_task(success()),
    }
    with pytest.raises(RuntimeError, match="provider failed"):
        await asyncio.wait_for(settle_pair(tasks, completed), 1)
    assert cancelled.is_set() and completed == {"success": "retained"}
    assert all(task.done() for task in tasks.values())


@pytest.mark.parametrize("structured", [False, True])
async def test_finalization_uses_private_last_tested_snapshot_not_author_mutations(structured):
    """A terminal author cannot regenerate or mutate the query/key after its score."""
    seen = []

    async def capture_reference(tested, packet):
        seen.append(tested.model_copy(deep=True))
        return await reference(tested, packet)

    author = FakeAuthor(structured=structured, changed=True)
    result = await run(author, render=capture_reference)
    assert result.finalized is not None
    assert seen[0] == draft(structured)
    assert result.finalized.task.query.text == draft(structured).question


async def test_finalization_selects_last_tested_round_instead_of_first():
    """A supported revision must publish the question actually scored in the last round."""

    class Runner(FakeRunner):
        async def assess(self, question, result, session, deadline):
            self.expected = 2 if session.cycle == 1 else 3
            return await super().assess(question, result, session, deadline)

    result = await run(FakeAuthor(rounds=2), Runner())
    assert result.finalized is not None and len(result.cycles) == 2
    assert result.finalized.task.query.text == "Revised question for round 2"


async def test_completed_reference_cannot_publish_without_qualifying_scores():
    """Citation completion cannot substitute for a valid paired miss."""
    runner = FakeRunner(expected=2)
    result = await run(runner=runner)
    assert result.finalized is None and result.error_type == "not_paired_miss"
    assert not runner.reference_calls


async def test_concurrent_finish_accepts_and_renders_only_once():
    """Concurrent tool submissions must not duplicate rendering or terminal acceptance."""
    rendered = []

    async def render(tested, packet):
        rendered.append(packet)
        await asyncio.sleep(0)
        return await reference(tested, packet)

    class Author(FakeAuthor):
        async def run(self, *, finish, **kwargs):
            async def concurrent_finish(declaration):
                outcomes = await asyncio.gather(finish(declaration), finish(declaration), return_exceptions=True)
                accepted = [value for value in outcomes if not isinstance(value, Exception)]
                rejected = [value for value in outcomes if isinstance(value, ValueError)]
                assert len(accepted) == len(rejected) == 1
                assert "terminal declaration" in str(rejected[0])
                return accepted[0]

            return await super().run(finish=concurrent_finish, **kwargs)

    result = await run(Author(), render=render)
    assert result.finalized is not None and len(rendered) == 1


@pytest.mark.parametrize("contradiction", [False, True])
async def test_report_that_omits_or_contradicts_tested_answer_cannot_publish(contradiction):
    runner = FakeRunner()
    runner.reference_assessments.append(
        FastJudgeAssessment.model_validate(
            {
                "expected_components": [
                    {"component_id": "item", "status": "correct" if contradiction else "omitted"}
                ],
                "excessive_components": [{"component_id": "different answer"}] if contradiction else [],
            }
        )
    )
    result = await run(runner=runner)
    assert result.finalized is None and result.reference is None
    assert result.error_type == "ReferenceValidationError"
    assert len(result.reference_consistency_assessments) == 1
    assert len(result.cycles) == 1 and set(result.cycles[0].f1_scores.values()) == {0.333333}


async def test_report_assessment_provider_failure_cannot_be_treated_as_consistent():
    class Runner(FakeRunner):
        async def assess_reference(self, *args):
            raise RuntimeError("assessment unavailable")

    result = await run(runner=Runner())
    assert result.status == "operational_failure" and result.error_type == "RuntimeError"
    assert result.finalized is None and not result.reference_consistency_assessments


def test_solver_miss_f1_boundary_and_author_prompt_sync():
    assert 0.333333 <= SOLVER_MISS_F1 < 0.333334
    assert SOLVER_MISS_F1 < 0.5
    for mode in ("plain_text", "structured"):
        prompt = author_prompt(mode)
        assert "<= 1/3, ~0.333333" in prompt
        assert "> 1/3, ~0.333333" in prompt
        assert "<=0.5" not in prompt
        assert ">0.5" not in prompt
        assert "<=0.33" not in prompt
        assert ">0.33" not in prompt


async def test_pipeline_solver_miss_f1_override_controls_paired_miss_threshold():
    default_result = await run(runner=FakeRunner(correct=1, expected=2))
    assert default_result.finalized is None and default_result.error_type == "not_paired_miss"
    assert set(default_result.cycles[0].f1_scores.values()) == {0.5}

    relaxed_result = await run(runner=FakeRunner(correct=1, expected=2), solver_miss_f1=0.5)
    assert relaxed_result.finalized is not None
    assert set(relaxed_result.cycles[0].f1_scores.values()) == {0.5}

    strict_result = await run(runner=FakeRunner(correct=1, expected=3), solver_miss_f1=0.25)
    assert strict_result.finalized is None and strict_result.error_type == "not_paired_miss"


@pytest.mark.parametrize("bad_threshold", [-0.01, 1.01, float("nan"), float("inf")])
def test_pipeline_rejects_out_of_range_solver_miss_f1(bad_threshold):
    with pytest.raises(ValueError, match="solver_miss_f1"):
        CandidatePipeline(
            author=FakeAuthor(),
            runner=FakeRunner(),
            render_reference=reference,
            solver_miss_f1=bad_threshold,
        )


async def test_oversize_non_ascii_draft_header_rejected_before_any_solver_call():
    """Rubric payloads exceeding MAX_REFERENCE_RUBRIC_CHARS must reject before paid solvers run."""
    from pydantic import ValidationError

    oversize_korean = "가" * 80_001
    base = draft()
    with pytest.raises(ValidationError, match="exceeds maximum length"):
        base.__class__(**(base.model_dump() | {"answer_components": [oversize_korean]}))

    class MutatingAuthor(FakeAuthor):
        async def run(self, *, session, mode, deadline, challenge, finish, checkpoint):
            bad_draft = draft()
            bad_draft.answer_components = [oversize_korean]
            return await challenge(bad_draft, 1)

    runner = FakeRunner()
    result = await run(MutatingAuthor(), runner)
    assert result.finalized is None and result.error_type == "ValidationError"
    assert runner.calls == [] and result.cycles == []


async def test_candidate_pipeline_failure_logs_safe_rpc_fields_without_raw_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from harnyx_commons.observability.error_fields import classify_rpc_error_diagnostic, validate_rpc_method

    class _FakeRpcError(RuntimeError):
        def safe_log_fields(self) -> dict[str, object]:
            method = validate_rpc_method("fs/createDirectory")
            return {
                "rpc_code": -32603,
                "rpc_method": method,
                "rpc_diagnostic": classify_rpc_error_diagnostic(
                    -32603,
                    "No space left on device (os error 28); secret=private-draft-answer",
                ),
            }

    caplog.set_level(logging.DEBUG, logger="harnyx_commons.miner_task_generation")
    result = await run(runner=FakeRunner(failure=_FakeRpcError("secret=private-draft-answer")))

    assert result.status == "operational_failure"
    records = [record for record in caplog.records if record.message == "task_generation.failed"]
    assert len(records) == 1
    assert records[0].__dict__["data"] == {
        "task_id": "candidate",
        "exception_type": "_FakeRpcError",
        "rpc_code": -32603,
        "rpc_method": "fs/createDirectory",
        "rpc_diagnostic": "disk_full_enospc",
    }
    assert all(record.message != "task_generation.failure.details" for record in caplog.records)
    assert "private-draft-answer" not in caplog.text
    assert "private-draft-answer" not in repr([record.__dict__.get("data") for record in caplog.records])


@pytest.mark.parametrize("structured", [False, True])
async def test_on_draft_frozen_triggers_once_on_paired_miss_with_isolated_deep_copy(structured):
    calls = []

    async def hook(session, frozen_draft, trigger_reason, trigger_round):
        calls.append((session, frozen_draft, trigger_reason, trigger_round))
        # Mutating the hook draft must never mutate last_tested_draft or finalized output.
        frozen_draft.question = "MUTATED BY HOOK"
        frozen_draft.answer = "MUTATED ANSWER"
        frozen_draft.source_support.clear()

    author = FakeAuthor(structured=structured, duplicate=True)
    runner = FakeRunner()
    result = await run(author, runner, on_draft_frozen=hook)

    assert result.finalized is not None
    assert result.status == "finalized"
    assert len(calls) == 1
    session, frozen_draft, trigger_reason, trigger_round = calls[0]
    assert session.task_id == "candidate"
    assert trigger_reason == "paired_miss"
    assert trigger_round == 1
    assert isinstance(frozen_draft, type(draft(structured)))
    assert result.finalized.task.query.text == draft(structured).question
    assert result.finalized.task.reference_answer.text == draft(structured).answer


async def test_on_draft_frozen_triggers_once_on_round_5_and_not_on_earlier_non_miss_rounds():
    calls = []

    def sync_hook(session, frozen_draft, trigger_reason, trigger_round):
        calls.append((session.task_id, frozen_draft.question, trigger_reason, trigger_round))

    author = FakeAuthor(rounds=5)
    runner = FakeRunner(expected=2)
    result = await run(author, runner, on_draft_frozen=sync_hook)

    assert result.finalized is not None
    assert result.status == "finalized"
    assert calls == [("candidate", "Revised question for round 5", "round_5", 5)]


async def test_on_draft_frozen_fails_open_on_exception_and_never_swallows_cancellation(caplog):
    async def failing_hook(_session, _draft, _reason, _round):
        raise RuntimeError("shadow hook boom")

    caplog.set_level(logging.WARNING, logger="harnyx_commons.miner_task_generation")
    result = await run(FakeAuthor(), FakeRunner(), on_draft_frozen=failing_hook)
    assert result.finalized is not None
    assert result.status == "finalized"
    warning = next(rec for rec in caplog.records if rec.message == "task_generation.on_draft_frozen.failed")
    assert warning.__dict__["data"]["trigger_reason"] == "paired_miss"
    assert warning.__dict__["data"]["trigger_round"] == 1
    assert warning.__dict__["data"]["exception_type"] == "RuntimeError"

    async def cancelling_hook(_session, _draft, _reason, _round):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await run(FakeAuthor(), FakeRunner(), on_draft_frozen=cancelling_hook)
