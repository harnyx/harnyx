from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

import harnyx_commons.miner_task_scoring as miner_task_scoring
from harnyx_commons.domain.miner_task import (
    F1_DEEP_SCORING_VERSION,
    AnswerCitation,
    CitationExcerpt,
    MinerTask,
    Query,
    ReferenceAnswer,
    ReferenceAnswerRubric,
    Response,
    ScorerReasoning,
)
from harnyx_commons.llm.provider import BaseLlmProvider, LlmRetryExhaustedError
from harnyx_commons.llm.providers.saygm import SayGmLlmProvider
from harnyx_commons.llm.retry_utils import RetryPolicy
from harnyx_commons.llm.routing import RoutedLlmProvider
from harnyx_commons.llm.schema import (
    AbstractLlmRequest,
    LlmChoice,
    LlmChoiceMessage,
    LlmMessageContentPart,
    LlmResponse,
    LlmUsage,
    Timeout,
)
from harnyx_commons.miner_task_fast_scoring import FastJudgeAssessment
from harnyx_commons.miner_task_scoring import (
    _MAX_RENDERED_CITATIONS,
    EvaluationScoringConfig,
    EvaluationScoringService,
    _PairwisePreference,
)

pytestmark = pytest.mark.anyio("asyncio")


class StubLlmProvider:
    def __init__(
        self,
        pairwise_results: list[tuple[str, str | None, int | None]],
    ) -> None:
        self._pairwise_results = pairwise_results
        self.requests: list[object] = []

    async def invoke(self, request: object) -> object:
        self.requests.append(request)
        if not self._pairwise_results:
            raise RuntimeError("missing pairwise preference")
        preferred_position, reasoning_text, reasoning_tokens = self._pairwise_results.pop(0)
        return _pairwise_response(
            preferred_position=preferred_position,
            reasoning_text=reasoning_text,
            reasoning_tokens=reasoning_tokens,
        )

    async def aclose(self) -> None:
        return None


class AliasStubLlmProvider:
    def __init__(self, chosen_answers: list[str]) -> None:
        self._chosen_answers = chosen_answers
        self.requests: list[object] = []

    async def invoke(self, request: object) -> object:
        self.requests.append(request)
        if not self._chosen_answers:
            raise RuntimeError("missing pairwise preference")
        chosen_answer = self._chosen_answers.pop(0)
        return LlmResponse(
            id="stub-response",
            choices=(
                LlmChoice(
                    index=0,
                    message=LlmChoiceMessage(
                        role="assistant",
                        content=(),
                        reasoning=None,
                    ),
                ),
            ),
            usage=LlmUsage(),
            postprocessed={"chosen_answer": chosen_answer},
        )

    async def aclose(self) -> None:
        return None


class SequenceLlmProvider:
    def __init__(self, outcomes: list[LlmResponse | Exception]) -> None:
        self._outcomes = outcomes
        self.requests: list[object] = []
        self.requests_by_side: dict[str, list[object]] = {"miner_first": [], "reference_first": []}

    async def invoke(self, request: object) -> LlmResponse:
        self.requests.append(request)
        self.requests_by_side[_pairwise_side(request)].append(request)
        if not self._outcomes:
            raise RuntimeError("missing pairwise outcome")
        outcome = self._outcomes.pop(0)
        return _resolve_llm_outcome(outcome)

    async def aclose(self) -> None:
        return None


class FastSequenceLlmProvider:
    def __init__(self, outcomes: list[LlmResponse | Exception]) -> None:
        self._outcomes = outcomes
        self.requests: list[AbstractLlmRequest] = []

    async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
        self.requests.append(request)
        if not self._outcomes:
            raise RuntimeError("missing fast scoring outcome")
        return _resolve_llm_outcome(self._outcomes.pop(0))

    async def aclose(self) -> None:
        return None


class RetryWrappedSequenceLlmProvider(BaseLlmProvider):
    def __init__(self, outcomes: list[LlmResponse | Exception], *, hold_sides: tuple[str, ...] = ()) -> None:
        super().__init__(provider_label="chutes")
        self._outcomes = outcomes
        self._hold_sides = set(hold_sides)
        self._release_held = asyncio.Event()
        self.requests: list[AbstractLlmRequest] = []
        self.requests_by_side: dict[str, list[AbstractLlmRequest]] = {"miner_first": [], "reference_first": []}

    async def _invoke(self, request: AbstractLlmRequest) -> LlmResponse:
        async def _call(current_request: AbstractLlmRequest) -> LlmResponse:
            self.requests.append(current_request)
            side = _pairwise_side(current_request)
            self.requests_by_side[side].append(current_request)
            if side in self._hold_sides:
                await self._release_held.wait()
            if not self._outcomes:
                raise RuntimeError("missing pairwise outcome")
            outcome = self._outcomes.pop(0)
            return _resolve_llm_outcome(outcome)

        return await self._call_with_retry(
            request,
            call_coro=_call,
            verifier=lambda _: (True, False, None),
            policy=request.retry_policy,
        )


class ConcurrentPairwiseLlmProvider:
    def __init__(
        self,
        outcomes_by_side_and_model: dict[tuple[str, str], list[LlmResponse | Exception]],
        *,
        wait_for_both_primary: bool = False,
        hold_sides: tuple[str, ...] = (),
    ) -> None:
        self._outcomes = outcomes_by_side_and_model
        self._wait_for_both_primary = wait_for_both_primary
        self._hold_sides = set(hold_sides)
        self._both_primary_started = asyncio.Event()
        self._started_changed = asyncio.Event()
        self._release_held = asyncio.Event()
        self.requests: list[object] = []
        self.requests_by_side: dict[str, list[object]] = {"miner_first": [], "reference_first": []}
        self.started_primary_sides: set[str] = set()
        self.cancelled_sides: set[str] = set()
        self.in_flight = 0
        self.max_in_flight = 0

    def release_held_sides(self) -> None:
        self._release_held.set()

    async def wait_for_started_sides(self, sides: set[str]) -> None:
        while not sides.issubset(self.started_primary_sides):
            self._started_changed.clear()
            await self._started_changed.wait()

    async def invoke(self, request: object) -> LlmResponse:
        side = _pairwise_side(request)
        self.requests.append(request)
        self.requests_by_side[side].append(request)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if request.model == "primary-judge" or request.model == "judge-model":
                self.started_primary_sides.add(side)
                self._started_changed.set()
                if self.started_primary_sides == {"miner_first", "reference_first"}:
                    self._both_primary_started.set()
                if self._wait_for_both_primary:
                    await self._both_primary_started.wait()
            if side in self._hold_sides:
                await self._release_held.wait()
            outcomes = self._outcomes.get((side, request.model))
            if not outcomes:
                raise RuntimeError(f"missing pairwise outcome for {side}/{request.model}")
            return _resolve_llm_outcome(outcomes.pop(0))
        except asyncio.CancelledError:
            self.cancelled_sides.add(side)
            raise
        finally:
            self.in_flight -= 1

    async def aclose(self) -> None:
        return None


def _resolve_llm_outcome(outcome: LlmResponse | Exception) -> LlmResponse:
    if type(outcome) is LlmResponse:
        return outcome
    raise outcome


def _pairwise_payload(request: object) -> dict[str, object]:
    user_prompt = request.messages[1].content[0].text
    _, payload_json = user_prompt.split("Payload:\n", 1)
    return json.loads(payload_json)


def _fast_payload(request: AbstractLlmRequest) -> dict[str, object]:
    user_prompt = request.messages[1].content[0].text
    _, payload_json = user_prompt.split("Payload:\n", 1)
    return json.loads(payload_json)


def _pairwise_side(request: object) -> str:
    payload = _pairwise_payload(request)
    first_answer = payload["answers"][0]["answer_text"]
    return "miner_first" if first_answer.startswith("Miner") else "reference_first"


def _pairwise_response(
    *,
    preferred_position: str,
    reasoning_text: str | None,
    reasoning_tokens: int | None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    metadata: dict[str, object] | None = None,
) -> LlmResponse:
    return LlmResponse(
        id="stub-response",
        choices=(
            LlmChoice(
                index=0,
                message=LlmChoiceMessage(
                    role="assistant",
                    content=(),
                    reasoning=reasoning_text,
                ),
            ),
        ),
        usage=LlmUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
        postprocessed={"preferred_position": preferred_position},
        metadata=metadata,
    )


def _fast_response(
    *,
    expected_components: list[dict[str, object]],
    excessive_components: list[dict[str, object]],
    reasoning_text: str | None = None,
    reasoning_tokens: int | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    metadata: dict[str, object] | None = None,
) -> LlmResponse:
    return LlmResponse(
        id="fast-stub-response",
        choices=(
            LlmChoice(
                index=0,
                message=LlmChoiceMessage(
                    role="assistant",
                    content=(),
                    reasoning=reasoning_text,
                ),
            ),
        ),
        usage=LlmUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
        postprocessed={
            "expected_components": expected_components,
            "excessive_components": excessive_components,
        },
        metadata=metadata,
    )


def _raw_structured_response(payload: object) -> LlmResponse:
    return LlmResponse(
        id="raw-structured-response",
        choices=(
            LlmChoice(
                index=0,
                message=LlmChoiceMessage(
                    role="assistant",
                    content=(LlmMessageContentPart(type="text", text=json.dumps(payload)),),
                ),
            ),
        ),
        usage=LlmUsage(),
    )


@pytest.mark.parametrize("fast", (False, True))
async def test_competition_scoring_retains_universal_f1_without_changing_native_score(fast: bool) -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the value.", fast=fast),
        reference_answer=ReferenceAnswer(text="Reference value."),
    )
    outcomes = [
        _fast_response(
            expected_components=[{"component_id": "value", "status": "correct"}],
            excessive_components=[{"component_id": "extra"}],
            prompt_tokens=10,
            completion_tokens=2,
            total_tokens=12,
        )
    ]
    if not fast:
        outcomes.extend(
            _pairwise_response(
                preferred_position="first",
                reasoning_text=None,
                reasoning_tokens=None,
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
            )
            for _ in range(2)
        )
    provider = FastSequenceLlmProvider(outcomes)
    service = EvaluationScoringService(provider, EvaluationScoringConfig(provider="chutes", model="judge"))
    result = await service.score(
        task=task, response=Response(text="Miner value and extra."), scoring_contract="f1-deep-v1"
    )
    assert isinstance(result, miner_task_scoring.EvaluationScoringResult)
    assert result.score_breakdown.f1_score == pytest.approx(0.666667)
    assert result.score_breakdown.f1_score_evidence is not None
    assert result.total_score == pytest.approx(0.666667 if fast else 0.5)
    assert result.scoring_version == "f1-deep-v1"
    assert result.judge_usage.call_count == (1 if fast else 3)
    assert result.judge_usage.total_tokens == (12 if fast else 36)
    assert result.score_breakdown.fast_score_evidence is None


async def test_deep_competition_cannot_succeed_with_only_f1_and_retains_its_judge_usage() -> None:
    task = MinerTask(
        task_id=uuid4(), query=Query(text="Name the value."), reference_answer=ReferenceAnswer(text="Value.")
    )
    provider = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[{"component_id": "value", "status": "correct"}],
                excessive_components=[],
                prompt_tokens=10,
                completion_tokens=2,
                total_tokens=12,
            ),
            RuntimeError("deep judge failed"),
            _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
        ]
    )
    service = EvaluationScoringService(provider, EvaluationScoringConfig(provider="chutes", model="judge"))
    with pytest.raises(RuntimeError, match="deep judge failed") as caught:
        await service.score(task=task, response=Response(text="Miner value."), scoring_contract="f1-deep-v1")
    assert caught.value.judge_usage.total_tokens >= 12


async def test_scoring_service_returns_pairwise_score_directly() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    service = EvaluationScoringService(
        llm_provider=StubLlmProvider([("first", None, None), ("second", None, None)]),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Miner says 42."))

    assert score.comparison_score == pytest.approx(1.0)
    assert score.total_score == pytest.approx(1.0)


async def test_plain_pairwise_prompt_remains_free_of_structured_output_instructions() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    await service.score(task=task, response=Response(text="Miner says 42."))

    payload = _pairwise_payload(llm.requests[0])

    assert "output_contract" not in payload


async def test_structured_pairwise_payload_preserves_exact_public_output_contract() -> None:
    """Future failure: judge payload must retain field meanings and constraints visible to miners."""
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Candidate result",
        "type": "object",
        "properties": {
            "candidate": {
                "type": "string",
                "description": "Candidate name as printed in the source.",
                "minLength": 1,
            },
            "explanation": {
                "type": "string",
                "description": "Explain the researched result and cite each material claim with [[n]].",
            },
            "scores": {
                "type": "array",
                "description": "Atomic integer scores in requested order; do not add citation syntax.",
                "minItems": 1,
                "items": {"type": "integer", "minimum": 0},
            },
        },
        "required": ["candidate", "explanation", "scores"],
        "additionalProperties": False,
    }
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Return the candidate and scores.", output_schema=schema),
        reference_answer=ReferenceAnswer(
            text='{"candidate":"A","explanation":"Supported result [[1]].","scores":[1,2]}'
        ),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    await service.score(
        task=task,
        response=Response(output={"candidate": "A", "explanation": "Supported result [[1]].", "scores": [1, 2]}),
    )

    payload = _pairwise_payload(llm.requests[0])
    assert payload["output_contract"] == schema
    assert "output_schema" not in payload


async def test_scoring_service_cancels_sibling_when_miner_first_exhausts() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    miner_first_error = LlmRetryExhaustedError(
        "miner first exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model"},
        ),
    )
    llm = ConcurrentPairwiseLlmProvider(
        {("miner_first", "judge-model"): [miner_first_error], ("reference_first", "judge-model"): []},
        hold_sides=("reference_first",),
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await asyncio.wait_for(
            service.score(task=task, response=Response(text="Miner says 42.")),
            timeout=1.0,
        )

    assert raised.value is miner_first_error
    assert "reference_first" in llm.cancelled_sides
    assert raised.value.judge_usage.call_count == 1
    assert raised.value.evaluation_trace.scoring_judge_retry_reasons == ("interrupted",)
    assert raised.value.evaluation_trace.scoring_judge_status == "exhausted"


async def test_scoring_service_cancels_sibling_when_pairwise_fails_without_retry_exhaustion() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    miner_first_error = RuntimeError("provider rejected request")
    llm = ConcurrentPairwiseLlmProvider(
        {("miner_first", "judge-model"): [miner_first_error], ("reference_first", "judge-model"): []},
        hold_sides=("reference_first",),
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(RuntimeError, match="provider rejected request") as raised:
        await asyncio.wait_for(
            service.score(task=task, response=Response(text="Miner says 42.")),
            timeout=1.0,
        )

    assert raised.value is miner_first_error
    assert "reference_first" in llm.cancelled_sides
    assert not hasattr(raised.value, "judge_usage")
    assert raised.value.evaluation_trace.scoring_judge_retry_reasons == ("interrupted",)
    assert raised.value.evaluation_trace.scoring_judge_status == "failed"


async def test_scoring_service_runs_swapped_pairwise_calls_concurrently() -> None:
    """Future failure: serial judge calls would double pairwise scoring latency."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = ConcurrentPairwiseLlmProvider(
        {
            ("miner_first", "judge-model"): [
                _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None)
            ],
            ("reference_first", "judge-model"): [
                _pairwise_response(preferred_position="second", reasoning_text=None, reasoning_tokens=None)
            ],
        },
        wait_for_both_primary=True,
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    result = await asyncio.wait_for(
        service.score(task=task, response=Response(text="Miner says 42.")),
        timeout=1.0,
    )

    assert result.score_breakdown.total_score == pytest.approx(1.0)
    assert llm.max_in_flight == 2
    assert len(llm.requests_by_side["miner_first"]) == 1
    assert len(llm.requests_by_side["reference_first"]) == 1
    assert result.judge_usage.call_count == 2
    assert result.evaluation_trace is not None
    assert result.evaluation_trace.scoring_judge_attempt_count == 2


async def test_scoring_service_prefers_existing_non_retryable_error_when_both_sides_fail() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    miner_first_error = LlmRetryExhaustedError(
        "miner first exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model"},
        ),
    )
    non_retryable_error = RuntimeError("provider rejected request")
    llm = ConcurrentPairwiseLlmProvider(
        {
            ("miner_first", "judge-model"): [miner_first_error],
            ("reference_first", "judge-model"): [non_retryable_error],
        },
        wait_for_both_primary=True,
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(RuntimeError, match="provider rejected request") as raised:
        await asyncio.wait_for(
            service.score(task=task, response=Response(text="Miner says 42.")),
            timeout=1.0,
        )

    assert raised.value is non_retryable_error
    assert raised.value.evaluation_trace.scoring_judge_status == "failed"


async def test_scoring_service_reselects_failure_after_sibling_beats_cancellation_cleanup(monkeypatch) -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    miner_first_error = LlmRetryExhaustedError(
        "miner first exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model"},
        ),
    )
    reference_first_error = RuntimeError("provider rejected request")
    llm = ConcurrentPairwiseLlmProvider(
        {
            ("miner_first", "judge-model"): [miner_first_error],
            ("reference_first", "judge-model"): [reference_first_error],
        },
        hold_sides=("reference_first",),
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    original_cancel = miner_task_scoring._cancel_unfinished_pairwise_tasks

    async def release_sibling_then_cancel(pair_tasks: object) -> None:
        llm.release_held_sides()
        await asyncio.sleep(0)
        await original_cancel(pair_tasks)

    monkeypatch.setattr(miner_task_scoring, "_cancel_unfinished_pairwise_tasks", release_sibling_then_cancel)

    with pytest.raises(RuntimeError, match="provider rejected request") as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value is reference_first_error
    assert raised.value.evaluation_trace.scoring_judge_status == "failed"


async def test_scoring_service_reports_retry_exhausted_when_both_sides_exhaust() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    miner_first_error = LlmRetryExhaustedError(
        "miner first exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model"},
        ),
    )
    reference_first_error = LlmRetryExhaustedError(
        "reference first exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=4,
            prompt_tokens=13,
            completion_tokens=7,
            total_tokens=20,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model"},
        ),
    )
    llm = ConcurrentPairwiseLlmProvider(
        {
            ("miner_first", "judge-model"): [miner_first_error],
            ("reference_first", "judge-model"): [reference_first_error],
        },
        wait_for_both_primary=True,
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await asyncio.wait_for(
            service.score(task=task, response=Response(text="Miner says 42.")),
            timeout=1.0,
        )

    assert raised.value is miner_first_error
    assert raised.value.evaluation_trace.scoring_judge_status == "exhausted"


async def test_scoring_service_propagates_external_cancellation() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = ConcurrentPairwiseLlmProvider(
        {("miner_first", "judge-model"): [], ("reference_first", "judge-model"): []},
        hold_sides=("miner_first", "reference_first"),
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    scoring_task = asyncio.create_task(service.score(task=task, response=Response(text="Miner says 42.")))
    await asyncio.wait_for(llm.wait_for_started_sides({"miner_first", "reference_first"}), timeout=1.0)
    scoring_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await scoring_task

    assert llm.cancelled_sides == {"miner_first", "reference_first"}


async def test_scoring_service_tries_next_candidate_after_true_retry_exhaustion() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = SequenceLlmProvider(
        [
            LlmRetryExhaustedError("primary exhausted"),
            _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
            _pairwise_response(preferred_position="second", reasoning_text=None, reasoning_tokens=None),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )

    score = await service.score(task=task, response=Response(text="Miner says 42."))

    assert score.comparison_score == pytest.approx(1.0)
    assert [request.model for request in llm.requests_by_side["miner_first"]] == [
        "primary-judge",
        "fallback-judge",
    ]
    assert [request.model for request in llm.requests_by_side["reference_first"]] == ["primary-judge"]


@pytest.mark.parametrize("failure", ["prefill", "after_billable_response"])
async def test_saygm_retry_exhaustion_advances_scoring_fallback_and_retains_settled_charges(failure: str) -> None:
    calls: dict[tuple[str, str], int] = {}

    def stream(content: str, cost: int) -> bytes:
        events = [
            {"id": "scoring-test", "choices": [{"index": 0, "delta": {"content": content}}]},
            {"id": "scoring-test", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
            {
                "id": "scoring-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 9,
                    "cost_nano_usd": cost,
                },
            },
        ]
        return ("".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n").encode()

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        key = (body["model"], body["messages"][1]["content"])
        calls[key] = calls.get(key, 0) + 1
        if body["model"] == "gpt-oss-20b":
            if failure == "prefill":
                await asyncio.sleep(1)
            elif calls[key] == 1:
                return httpx.Response(200, content=stream("invalid verdict", 100000))
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, content=stream('{"preferred_position":"first"}', 200000))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        gateway = SayGmLlmProvider(api_key=SecretStr("key"), client=client)
        routed = RoutedLlmProvider(
            surface="scoring",
            default_provider="chutes",
            overrides={"scoring": {"gpt-oss-20b": "saygm", "glm-5.2": "saygm"}},
            allowed_providers={"chutes", "saygm"},
            resolve_provider=lambda _: gateway,
        )
        service = EvaluationScoringService(
            llm_provider=routed,
            config=EvaluationScoringConfig(
                provider="chutes",
                model="gpt-oss-20b",
                fallback_models=("glm-5.2",),
                timeout_seconds=5.0,
                prefill_timeout_seconds=0.02 if failure == "prefill" else 5.0,
                retry_policy=RetryPolicy(attempts=3, initial_ms=0, max_ms=0, jitter=0),
            ),
        )
        result = await service.score(
            task=MinerTask(
                task_id=uuid4(),
                query=Query(text="What is the answer?"),
                reference_answer=ReferenceAnswer(text="42"),
            ),
            response=Response(text="Miner says 42."),
        )
    assert sum(count for (model, _), count in calls.items() if model == "glm-5.2") == 2
    assert result.judge_usage.actual_cost_usd == pytest.approx(
        0.0006 if failure == "after_billable_response" else 0.0004
    )
    assert result.evaluation_trace.scoring_judge_attempt_count == 8
    assert result.evaluation_trace.scoring_judge_selected_routes == ("saygm/gpt-oss-20b", "saygm/glm-5.2")


async def test_scoring_service_does_not_advance_after_non_retryable_failure() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = SequenceLlmProvider([RuntimeError("provider rejected request")])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )

    with pytest.raises(RuntimeError, match="provider rejected request"):
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert [request.model for request in llm.requests_by_side["miner_first"]] == ["primary-judge"]
    assert "fallback-judge" not in {request.model for request in llm.requests_by_side["miner_first"]}


async def test_scoring_service_attaches_partial_judge_usage_to_second_pair_failure() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    retry_error = LlmRetryExhaustedError(
        "second pair exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model", "actual_cost_usd": 0.02},
        ),
    )
    llm = SequenceLlmProvider(
        [
            _pairwise_response(
                preferred_position="first",
                reasoning_text=None,
                reasoning_tokens=3,
                prompt_tokens=11,
                completion_tokens=5,
                total_tokens=16,
                metadata={"selected_provider": "chutes", "selected_model": "judge-model", "actual_cost_usd": 0.01},
            ),
            retry_error,
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value is retry_error
    assert raised.value.judge_usage.call_count == 2
    assert raised.value.judge_usage.prompt_tokens == 18
    assert raised.value.judge_usage.completion_tokens == 9
    assert raised.value.judge_usage.total_tokens == 27
    assert raised.value.judge_usage.reasoning_tokens == 5
    assert raised.value.judge_usage.actual_cost_usd == pytest.approx(0.03)


async def test_scoring_service_attaches_failed_usage_when_first_pair_exhausts() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    retry_error = LlmRetryExhaustedError(
        "first pair exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "judge-model", "actual_cost_usd": 0.02},
        ),
    )
    service = EvaluationScoringService(
        llm_provider=ConcurrentPairwiseLlmProvider(
            {("miner_first", "judge-model"): [retry_error], ("reference_first", "judge-model"): []},
            hold_sides=("reference_first",),
        ),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value is retry_error
    assert raised.value.judge_usage.call_count == 1
    assert raised.value.judge_usage.prompt_tokens == 7
    assert raised.value.judge_usage.completion_tokens == 4
    assert raised.value.judge_usage.total_tokens == 11
    assert raised.value.judge_usage.reasoning_tokens == 2
    assert raised.value.judge_usage.actual_cost_usd == pytest.approx(0.02)


async def test_scoring_service_preserves_retry_tokens_when_actual_cost_total_unavailable() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    retry_error = LlmRetryExhaustedError(
        "first pair exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=5,
            prompt_tokens=18,
            completion_tokens=9,
            total_tokens=27,
            metadata={
                "selected_provider": "chutes",
                "selected_model": "judge-model",
                "billable_response_count": 2,
            },
        ),
    )
    service = EvaluationScoringService(
        llm_provider=ConcurrentPairwiseLlmProvider(
            {("miner_first", "judge-model"): [retry_error], ("reference_first", "judge-model"): []},
            hold_sides=("reference_first",),
        ),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value is retry_error
    assert raised.value.judge_usage.call_count == 2
    assert raised.value.judge_usage.prompt_tokens == 18
    assert raised.value.judge_usage.completion_tokens == 9
    assert raised.value.judge_usage.total_tokens == 27
    assert raised.value.judge_usage.reasoning_tokens == 5
    assert raised.value.judge_usage.actual_cost_usd is None


async def test_scoring_service_counts_exhausted_primary_usage_before_fallback_success() -> None:
    """Future failure: fallback success must not erase the exhausted attempt's cost."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    primary_error = LlmRetryExhaustedError(
        "primary exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "primary-judge", "actual_cost_usd": 0.02},
        ),
    )
    llm = SequenceLlmProvider(
        [
            primary_error,
            _pairwise_response(
                preferred_position="first",
                reasoning_text=None,
                reasoning_tokens=3,
                prompt_tokens=11,
                completion_tokens=5,
                total_tokens=16,
                metadata={"selected_provider": "chutes", "selected_model": "fallback-judge", "actual_cost_usd": 0.01},
            ),
            _pairwise_response(
                preferred_position="second",
                reasoning_text=None,
                reasoning_tokens=4,
                prompt_tokens=13,
                completion_tokens=7,
                total_tokens=20,
                metadata={"selected_provider": "chutes", "selected_model": "primary-judge", "actual_cost_usd": 0.03},
            ),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )

    result = await service.score(task=task, response=Response(text="Miner says 42."))

    assert result.score_breakdown.comparison_score == pytest.approx(1.0)
    assert result.judge_usage.call_count == 3
    assert result.judge_usage.prompt_tokens == 31
    assert result.judge_usage.completion_tokens == 16
    assert result.judge_usage.total_tokens == 47
    assert result.judge_usage.reasoning_tokens == 9
    assert result.judge_usage.actual_cost_usd == pytest.approx(0.06)
    assert [request.model for request in llm.requests_by_side["miner_first"]] == [
        "primary-judge",
        "fallback-judge",
    ]
    assert [request.model for request in llm.requests_by_side["reference_first"]] == ["primary-judge"]


async def test_scoring_service_preserves_selected_provider_model_routes_across_fallbacks() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    primary_error = LlmRetryExhaustedError(
        "primary exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={
                "selected_provider": "chutes",
                "selected_model": "primary-judge",
                "attempts": 2,
                "retry_reasons": ("transport_error: provider transport failed",),
                "latency_ms_total": 123.45,
            },
        ),
    )
    glm_error = LlmRetryExhaustedError(
        "glm exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=3,
            prompt_tokens=11,
            completion_tokens=5,
            total_tokens=16,
            metadata={
                "selected_provider": "vertex",
                "selected_model": "zai-org/GLM-5.2-TEE",
                "attempts": 2,
                "retry_reasons": ("rate_limited: provider capacity exceeded",),
                "latency_ms_total": 300.0,
            },
        ),
    )
    llm = SequenceLlmProvider(
        [
            primary_error,
            glm_error,
            _pairwise_response(
                preferred_position="first",
                reasoning_text=None,
                reasoning_tokens=4,
                prompt_tokens=13,
                completion_tokens=7,
                total_tokens=20,
                metadata={
                    "selected_provider": "bedrock",
                    "selected_model": "moonshotai/Kimi-K2.6-TEE",
                    "attempts": 1,
                    "latency_ms_total": 100.0,
                },
            ),
            _pairwise_response(
                preferred_position="second",
                reasoning_text=None,
                reasoning_tokens=4,
                prompt_tokens=13,
                completion_tokens=7,
                total_tokens=20,
                metadata={
                    "selected_provider": "chutes",
                    "selected_model": "primary-judge",
                    "attempts": 1,
                    "latency_ms_total": 200.0,
                },
            ),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("zai-org/GLM-5.2-TEE", "moonshotai/Kimi-K2.6-TEE"),
        ),
    )

    result = await service.score(task=task, response=Response(text="Miner says 42."))

    assert result.evaluation_trace is not None
    assert result.evaluation_trace.scoring_judge_selected_routes == (
        "chutes/primary-judge",
        "vertex/zai-org/GLM-5.2-TEE",
        "bedrock/moonshotai/Kimi-K2.6-TEE",
    )
    assert result.evaluation_trace.scoring_judge_attempt_count == 6
    assert result.evaluation_trace.scoring_judge_retry_count == 2
    assert result.evaluation_trace.scoring_judge_retry_reasons == ("transport_error", "rate_limited")
    assert result.evaluation_trace.scoring_judge_duration_ms == pytest.approx(723.45)
    assert result.evaluation_trace.scoring_judge_status == "ok"


async def test_scoring_service_carries_failed_usage_when_final_fallback_has_no_response() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    primary_error = LlmRetryExhaustedError(
        "primary exhausted",
        response=_pairwise_response(
            preferred_position="first",
            reasoning_text=None,
            reasoning_tokens=2,
            prompt_tokens=7,
            completion_tokens=4,
            total_tokens=11,
            metadata={"selected_provider": "chutes", "selected_model": "primary-judge", "actual_cost_usd": 0.02},
        ),
    )
    fallback_error = LlmRetryExhaustedError(
        "fallback exhausted",
        attempts=2,
        retry_reasons=("timeout while waiting for provider",),
        latency_ms_total=250.0,
    )
    service = EvaluationScoringService(
        llm_provider=ConcurrentPairwiseLlmProvider(
            {
                ("miner_first", "primary-judge"): [primary_error],
                ("miner_first", "fallback-judge"): [fallback_error],
                ("reference_first", "primary-judge"): [],
            },
            hold_sides=("reference_first",),
        ),
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value is fallback_error
    assert raised.value.judge_usage.call_count == 1
    assert raised.value.judge_usage.prompt_tokens == 7
    assert raised.value.judge_usage.completion_tokens == 4
    assert raised.value.judge_usage.total_tokens == 11
    assert raised.value.judge_usage.reasoning_tokens == 2
    assert raised.value.judge_usage.actual_cost_usd == pytest.approx(0.02)
    assert raised.value.evaluation_trace.scoring_judge_selected_routes == (
        "chutes/primary-judge",
        "chutes/fallback-judge",
    )
    assert raised.value.evaluation_trace.scoring_judge_attempt_count == 3
    assert raised.value.evaluation_trace.scoring_judge_retry_count == 1
    assert raised.value.evaluation_trace.scoring_judge_retry_reasons == ("timeout", "interrupted")
    assert raised.value.evaluation_trace.scoring_judge_duration_ms == pytest.approx(250.0)
    assert raised.value.evaluation_trace.scoring_judge_status == "exhausted"


async def test_scoring_service_counts_accumulated_retry_usage_from_exhausted_provider_response() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    service = EvaluationScoringService(
        llm_provider=RetryWrappedSequenceLlmProvider(
            [
                _pairwise_response(
                    preferred_position="first",
                    reasoning_text=None,
                    reasoning_tokens=2,
                    prompt_tokens=7,
                    completion_tokens=4,
                    total_tokens=11,
                    metadata={"selected_provider": "chutes", "selected_model": "judge-model", "actual_cost_usd": 0.02},
                ),
                _pairwise_response(
                    preferred_position="first",
                    reasoning_text=None,
                    reasoning_tokens=3,
                    prompt_tokens=11,
                    completion_tokens=5,
                    total_tokens=16,
                    metadata={"selected_provider": "chutes", "selected_model": "judge-model", "actual_cost_usd": 0.01},
                ),
            ],
            hold_sides=("reference_first",),
        ),
        config=EvaluationScoringConfig(
            provider="chutes",
            model="judge-model",
            retry_policy=RetryPolicy(attempts=2, initial_ms=0, max_ms=0, jitter=0.0),
        ),
    )

    with pytest.raises(LlmRetryExhaustedError) as raised:
        await service.score(task=task, response=Response(text="Miner says 42."))

    assert raised.value.judge_usage.call_count == 2
    assert raised.value.judge_usage.prompt_tokens == 18
    assert raised.value.judge_usage.completion_tokens == 9
    assert raised.value.judge_usage.total_tokens == 27
    assert raised.value.judge_usage.reasoning_tokens == 5
    assert raised.value.judge_usage.actual_cost_usd == pytest.approx(0.03)


async def test_scoring_service_records_split_pairwise_decision() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Summarize the result."),
        reference_answer=ReferenceAnswer(text="Reference summary."),
    )
    service = EvaluationScoringService(
        llm_provider=StubLlmProvider([("first", None, None), ("first", None, None)]),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Miner summary."))

    assert score.comparison_score == pytest.approx(0.5)
    assert score.total_score == pytest.approx(0.5)


async def test_scoring_service_keeps_reasoning_effort_on_request_without_typed_thinking() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="google/gemma-4-31B-turbo-TEE",
            reasoning_effort="high",
        ),
    )

    await service.score(task=task, response=Response(text="Miner says 42."))

    request = llm.requests[0]
    assert request.reasoning_effort == "high"
    assert request.thinking is None


async def test_scoring_service_includes_notes_in_both_pairwise_orders() -> None:
    """Future failure: either judge ordering must retain each answer's public note."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Which answer is better?"),
        reference_answer=ReferenceAnswer(text="Reference answer.", note="Reference qualification."),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    await service.score(
        task=task,
        response=Response(text="Miner answer.", note="Miner qualification."),
    )

    forward_payload = _pairwise_payload(llm.requests[0])
    reverse_payload = _pairwise_payload(llm.requests[1])
    assert [answer["note"] for answer in forward_payload["answers"]] == [
        "Miner qualification.",
        "Reference qualification.",
    ]
    assert [answer["note"] for answer in reverse_payload["answers"]] == [
        "Reference qualification.",
        "Miner qualification.",
    ]


def test_structured_object_renders_deterministically_in_judge_answer_text() -> None:
    rendered = miner_task_scoring._render_answer_for_judge(
        position="first",
        answer=Response(output={"z": [1, None], "a": True}),
    )

    assert rendered["answer_text"] == '{"a":true,"z":[1,null]}'


def test_structured_string_renders_as_json_string_not_legacy_text() -> None:
    rendered = miner_task_scoring._render_answer_for_judge(
        position="first",
        answer=Response(output="structured string"),
    )

    assert rendered["answer_text"] == '"structured string"'


def test_pairwise_render_omits_dedicated_rubric_and_strips_legacy_headers_for_exact_parity() -> None:
    """Pairwise rendering must never leak dedicated rubric or legacy Format 3 headers."""
    report = "Detailed research report [[1]]."
    miner_response = Response(output={"capital": "Paris"}, note=report)
    clean_reference = ReferenceAnswer(
        text='{"capital":"Paris"}',
        note=report,
        rubric=ReferenceAnswerRubric(answer_components=("Paris",), scope="English name"),
    )
    legacy_header_only_reference = ReferenceAnswer(
        text="Paris",
        note='Required final-answer components: ["Paris"]\nScope: "English name"',
    )
    legacy_structured_reference = ReferenceAnswer(
        text='{"capital":"Paris"}',
        note=(
            'Required final-answer components: ["Paris"]\nScope: "English name"\n\n'
            f"---\nSupplementary reference note:\n{report}"
        ),
    )

    rendered_miner = miner_task_scoring._render_answer_for_judge(position="first", answer=miner_response)
    rendered_clean_ref = miner_task_scoring._render_answer_for_judge(position="first", answer=clean_reference)
    rendered_legacy_structured = miner_task_scoring._render_answer_for_judge(
        position="first", answer=legacy_structured_reference
    )
    assert rendered_clean_ref == rendered_miner
    assert rendered_legacy_structured == rendered_miner
    assert "rubric" not in rendered_clean_ref

    rendered_plain_miner = miner_task_scoring._render_answer_for_judge(position="second", answer=Response(text="Paris"))
    rendered_legacy_plain = miner_task_scoring._render_answer_for_judge(
        position="second", answer=legacy_header_only_reference
    )
    assert rendered_legacy_plain == rendered_plain_miner
    assert rendered_legacy_plain["note"] is None


async def test_scoring_requests_enforce_separate_first_output_and_total_limits() -> None:
    """Future failure: a judge receives a scalar timeout and aborts productive generation at the prefill limit."""
    config = EvaluationScoringConfig(provider="chutes", model="judge-model")
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(llm_provider=llm, config=config)
    task = MinerTask(
        task_id=uuid4(), query=Query(text="What is the answer?"), reference_answer=ReferenceAnswer(text="42")
    )

    await service.score(task=task, response=Response(text="42"))

    assert len(llm.requests) == 2
    assert all(request.timeout == Timeout(900.0, prefill=300.0) for request in llm.requests)
    assert len({request.internal_metadata["scoring_invocation_id"] for request in llm.requests}) == 2


async def test_scoring_service_preserves_positional_citations_and_caps_without_remapping() -> None:
    """Future failure: duplicate and unresolved positions must remain addressable by [[n]]."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Which answer is better?"),
        reference_answer=ReferenceAnswer(text="Reference answer."),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    citations = [
        AnswerCitation.model_validate({"url": "https://same-source.example.com", "title": "Title A", "note": "Note A"}),
        AnswerCitation.model_validate({"url": "https://same-source.example.com", "title": "Title A", "note": "Note A"}),
        None,
        AnswerCitation.model_validate({"url": "https://same-source.example.com", "title": "Title B", "note": "Note B"}),
        AnswerCitation.model_validate({"url": "https://miner.example.com", "note": "Miner note"}),
    ]
    citations.extend(
        AnswerCitation(url=f"https://extra-{index}.example.com") for index in range(_MAX_RENDERED_CITATIONS + 3)
    )

    await service.score(task=task, response=Response(text="Miner answer.", citations=tuple(citations)))

    payload = _pairwise_payload(llm.requests[0])
    validated_citations = payload["answers"][0]["validated_citations"]
    assert len(validated_citations) == _MAX_RENDERED_CITATIONS
    assert validated_citations[:4] == [
        {"url": "https://same-source.example.com", "title": "Title A", "excerpts": ["Note A"]},
        {"url": "https://same-source.example.com", "title": "Title A", "excerpts": ["Note A"]},
        None,
        {"url": "https://same-source.example.com", "title": "Title B", "excerpts": ["Note B"]},
    ]
    assert (
        validated_citations.count(
            {"url": "https://same-source.example.com", "title": "Title A", "excerpts": ["Note A"]}
        )
        == 2
    )


@pytest.mark.parametrize("excerpt_text", ["first", "a\x00b\ud800c", "é 漢 字"])
async def test_scoring_projects_two_passages_as_one_citation_in_both_orders(excerpt_text: str) -> None:
    """Passage boundaries must not shift citation indices or leak source metadata."""
    citation = AnswerCitation(
        url="https://example.com",
        excerpts=(
            CitationExcerpt(start=0, end=len(excerpt_text), text=excerpt_text),
            CitationExcerpt(start=20, end=26, text="second"),
        ),
    )
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="question"),
        reference_answer=ReferenceAnswer(text="reference", citations=(citation, None)),
    )
    llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    service = EvaluationScoringService(
        llm_provider=llm, config=EvaluationScoringConfig(provider="chutes", model="judge-model")
    )
    await service.score(task=task, response=Response(text="answer", citations=(citation, None)))
    assert len(llm.requests) == 2
    for request in llm.requests:
        request.messages[1].content[0].text.encode("utf-8")
        for answer in _pairwise_payload(request)["answers"]:
            assert answer["validated_citations"] == [
                {"url": "https://example.com", "excerpts": [excerpt_text, "second"]},
                None,
            ]


async def test_scoring_service_persists_joined_reasoning_trace_and_token_total() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Which answer is better?"),
        reference_answer=ReferenceAnswer(text="Reference answer."),
    )
    service = EvaluationScoringService(
        llm_provider=StubLlmProvider(
            [
                ("first", "Miner-first reasoning trace.", 11),
                ("second", "Reference-first reasoning trace.", 7),
            ]
        ),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Miner answer."))

    assert score.reasoning == ScorerReasoning(
        text="Miner-first reasoning trace.\n\n---\n\nReference-first reasoning trace.",
        reasoning_tokens=18,
    )


def test_pairwise_preference_accepts_chosen_answer_alias() -> None:
    parsed = _PairwisePreference.model_validate({"chosen_answer": "first"})

    assert parsed.preferred_position == "first"


async def test_scoring_service_accepts_chosen_answer_alias_from_live_shape() -> None:
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    service = EvaluationScoringService(
        llm_provider=AliasStubLlmProvider(["first", "second"]),
        config=EvaluationScoringConfig(provider="vertex-maas", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Miner says 42."))

    assert score.comparison_score == pytest.approx(1.0)
    assert score.total_score == pytest.approx(1.0)


async def test_fast_scoring_uses_one_citation_free_component_judgment() -> None:
    """Future failure: fast scoring must stay correctness-only and one-directional."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name all four required values.", fast=True),
        reference_answer=ReferenceAnswer(
            text="Alpha, beta, gamma, delta.",
            note="The order is not significant.",
            citations=(AnswerCitation(url="https://reference.example"),),
        ),
    )
    llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[
                    {"component_id": "alpha", "status": "correct"},
                    {"component_id": "beta", "status": "correct"},
                    {"component_id": "gamma", "status": "omitted"},
                    {"component_id": "delta", "status": "omitted"},
                ],
                excessive_components=[{"component_id": "epsilon"}],
                reasoning_text="Component comparison complete.",
                reasoning_tokens=9,
            )
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(
        task=task,
        response=Response(
            text="Alpha, beta, epsilon.",
            note="Gamma may also apply.",
            citations=(AnswerCitation(url="https://miner.example"),),
        ),
    )

    assert len(llm.requests) == 1
    request = llm.requests[0]
    assert tuple(message.role for message in request.messages) == ("system", "user")
    assert request.use_case == "miner_task_fast_correctness_judge"
    assert request.output_schema is FastJudgeAssessment
    payload = _fast_payload(request)
    assert payload == {
        "query": "Name all four required values.",
        "reference_answer": "Alpha, beta, gamma, delta.",
        "reference_note": "The order is not significant.",
        "miner_answer": "Alpha, beta, epsilon.",
    }
    assert "miner_note" not in payload
    assert "citation" not in json.dumps(payload).lower()
    assert score.comparison_score == pytest.approx(round(4 / 7, 6))
    assert score.total_score == pytest.approx(round(4 / 7, 6))
    assert score.scoring_version == "deepsearchqa-f1-v1"
    assert score.reasoning == ScorerReasoning(text="Component comparison complete.", reasoning_tokens=9)
    assert score.score_breakdown.fast_score_evidence is None
    assert "fast_score_evidence" not in score.score_breakdown.model_dump(mode="json")


async def test_fast_scoring_returns_zero_when_no_expected_component_is_correct() -> None:
    """Future failure: zero correct components must produce a deterministic zero score."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the first two planets from the Sun.", fast=True),
        reference_answer=ReferenceAnswer(text="Mercury and Venus."),
    )
    llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[
                    {"component_id": "Mercury", "status": "omitted"},
                    {"component_id": "Venus", "status": "omitted"},
                ],
                excessive_components=[{"component_id": "Mars"}],
            )
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Mars."))

    assert score.comparison_score == 0.0
    assert score.total_score == 0.0
    assert score.scoring_version == "deepsearchqa-f1-v1"
    assert score.score_breakdown.fast_score_evidence is None
    assert "fast_score_evidence" not in score.score_breakdown.model_dump(mode="json")


async def test_pairwise_scoring_omits_fast_score_evidence() -> None:
    """Future failure: ordinary score payloads must not gain a null fast-evidence field."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the answer?"),
        reference_answer=ReferenceAnswer(text="The answer is 42."),
    )
    service = EvaluationScoringService(
        llm_provider=StubLlmProvider([("first", None, None), ("second", None, None)]),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Miner says 42."))

    assert score.score_breakdown.fast_score_evidence is None
    assert "fast_score_evidence" not in score.score_breakdown.model_dump(mode="json")


async def test_fast_scoring_preserves_structured_answer_contract_and_omits_miner_note() -> None:
    """Future failure: structured fast answers must keep output_contract and reference_note without miner_note."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(
            text="Return the capital.",
            output_schema={
                "type": "object",
                "properties": {"capital": {"type": "string"}},
                "required": ["capital"],
                "additionalProperties": False,
            },
            fast=True,
        ),
        reference_answer=ReferenceAnswer(text='{"capital":"Paris"}', note="Use the English city name."),
    )
    llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[{"component_id": "capital", "status": "correct"}],
                excessive_components=[],
            )
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(
        task=task,
        response=Response(output={"capital": "Paris"}, note="No regional qualifier is needed."),
    )

    request = llm.requests[0]
    payload = _fast_payload(request)
    assert payload["output_contract"] == task.query.output_schema
    assert payload["miner_answer"] == '{"capital":"Paris"}'
    assert "miner_note" not in payload
    system_prompt = request.messages[0].content[0].text
    assert "Use `reference_note` only to qualify" in system_prompt
    assert "miner_note" not in system_prompt
    assert "cannot replace a missing component" not in system_prompt
    assert request.messages[1].content[0].text.startswith("Payload:\n{")
    assert score.total_score == pytest.approx(1.0)


async def test_fast_scoring_schema_rejects_invalid_component_sets_with_retry_feedback() -> None:
    """Future failure: malformed component judgments must enter structured-output recovery."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Return the answer.", fast=True),
        reference_answer=ReferenceAnswer(text="Expected."),
    )
    llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[{"component_id": "expected", "status": "correct"}],
                excessive_components=[],
            )
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    await service.score(task=task, response=Response(text="Expected."))
    request = llm.requests[0]
    invalid_payloads = (
        {
            "expected_components": [{"component_id": "expected", "status": "correct", "extra": "no"}],
            "excessive_components": [],
        },
        {
            "expected_components": [{"component_id": "expected", "is_correct": True}],
            "excessive_components": [],
        },
        {
            "expected_components": [{"component_id": "expected", "status": "wrong"}],
            "excessive_components": [],
        },
        {
            "expected_components": [{"component_id": "   ", "status": "correct"}],
            "excessive_components": [],
        },
        {
            "expected_components": [
                {"component_id": "Expected", "status": "correct"},
                {"component_id": " expected ", "status": "omitted"},
            ],
            "excessive_components": [],
        },
        {
            "expected_components": [{"component_id": "expected", "status": "correct"}],
            "excessive_components": [
                {"component_id": "Extra"},
                {"component_id": " extra "},
            ],
        },
        {
            "expected_components": [{"component_id": "Expected", "status": "correct"}],
            "excessive_components": [{"component_id": " expected "}],
        },
    )

    for invalid_payload in invalid_payloads:
        result = request.postprocessor(_raw_structured_response(invalid_payload))
        assert result.ok is False
        assert result.retryable is True
        assert result.recovery is not None
        assert result.recovery.kind == "retry_with_feedback"


async def test_fast_scoring_enforces_exact_rubric_slot_ids_through_postprocessor() -> None:
    """Fixed author rubrics must reject renamed or missing slot IDs with retry feedback."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name both items.", fast=True),
        reference_answer=ReferenceAnswer(
            text="Alpha and Beta.",
            note='Required final-answer components: ["Alpha", "Beta"]\nScope: "exact names"',
        ),
    )
    llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[
                    {"component_id": "c1", "status": "correct"},
                    {"component_id": "c2", "status": "incorrect_attempted"},
                ],
                excessive_components=[],
            )
        ]
    )
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    score = await service.score(task=task, response=Response(text="Alpha and Gamma."))
    assert score.total_score == pytest.approx(0.5)

    request = llm.requests[0]
    renamed_result = request.postprocessor(
        _raw_structured_response(
            {
                "expected_components": [
                    {"component_id": "alpha", "status": "correct"},
                    {"component_id": "beta", "status": "incorrect_attempted"},
                ],
                "excessive_components": [],
            }
        )
    )
    assert renamed_result.ok is False
    assert renamed_result.retryable is True
    assert renamed_result.recovery is not None
    assert renamed_result.recovery.kind == "retry_with_feedback"


async def test_fast_scoring_reuses_fallback_usage_trace_and_terminal_failure() -> None:
    """Future failure: fast mode must retain scorer fallback accounting and exhaustion."""
    primary_error = LlmRetryExhaustedError(
        "primary exhausted",
        response=_fast_response(
            expected_components=[{"component_id": "answer", "status": "incorrect_attempted"}],
            excessive_components=[],
            prompt_tokens=7,
            completion_tokens=3,
            total_tokens=10,
            metadata={"selected_provider": "chutes", "selected_model": "primary-judge"},
        ),
        attempts=2,
        retry_reasons=("structured output invalid",),
    )
    fallback_response = _fast_response(
        expected_components=[{"component_id": "answer", "status": "correct"}],
        excessive_components=[],
        prompt_tokens=11,
        completion_tokens=4,
        total_tokens=15,
        metadata={"selected_provider": "chutes", "selected_model": "fallback-judge"},
    )
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Return the answer.", fast=True),
        reference_answer=ReferenceAnswer(text="Answer."),
    )
    llm = FastSequenceLlmProvider([primary_error, fallback_response])
    service = EvaluationScoringService(
        llm_provider=llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )

    result = await service.score(task=task, response=Response(text="Answer."))

    assert [request.model for request in llm.requests] == ["primary-judge", "fallback-judge"]
    assert result.judge_usage.call_count == 2
    assert result.judge_usage.total_tokens == 25
    assert result.evaluation_trace is not None
    assert result.evaluation_trace.scoring_judge_selected_routes == (
        "chutes/primary-judge",
        "chutes/fallback-judge",
    )
    assert result.evaluation_trace.scoring_judge_status == "ok"

    terminal_llm = FastSequenceLlmProvider(
        [LlmRetryExhaustedError("primary exhausted"), LlmRetryExhaustedError("fallback exhausted")]
    )
    terminal_service = EvaluationScoringService(
        llm_provider=terminal_llm,
        config=EvaluationScoringConfig(
            provider="chutes",
            model="primary-judge",
            fallback_models=("fallback-judge",),
        ),
    )
    with pytest.raises(LlmRetryExhaustedError, match="fallback exhausted"):
        await terminal_service.score(task=task, response=Response(text="Answer."))


async def test_rating_quality_uses_two_orders_even_for_fast_queries() -> None:
    provider = StubLlmProvider([("first", "first reason", 1), ("second", "second reason", 2)])
    service = EvaluationScoringService(provider, EvaluationScoringConfig(provider="openai", model="stub"))
    result = await service.compare_quality(
        query=Query(text="Question", fast=True), first=Response(text="A"), second=Response(text="B")
    )
    assert result.quality_result == 1
    assert result.first_order_preference == "first"
    assert result.second_order_preference == "second"
    assert len(provider.requests) == 2
    assert result.reasoning is not None


async def test_deep_f1_failure_preserves_completed_pair_usage_and_cancels_remaining_judge() -> None:
    completed_pair, cancelled_pair = asyncio.Event(), asyncio.Event()

    class PartialProvider(FastSequenceLlmProvider):
        async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
            index = len(self.requests)
            self.requests.append(request)
            if index == 0:
                await completed_pair.wait()
                raise RuntimeError("F1 failed after one pair")
            if index == 1:
                completed_pair.set()
                return _pairwise_response(
                    preferred_position="first",
                    reasoning_text=None,
                    reasoning_tokens=None,
                    prompt_tokens=10,
                    completion_tokens=2,
                    total_tokens=12,
                )
            try:
                await asyncio.Event().wait()
            finally:
                cancelled_pair.set()
            raise AssertionError("unfinished judge must be cancelled")

    service = EvaluationScoringService(PartialProvider([]), EvaluationScoringConfig(provider="chutes", model="judge"))
    task = MinerTask(task_id=uuid4(), query=Query(text="Value?"), reference_answer=ReferenceAnswer(text="Value."))
    with pytest.raises(RuntimeError, match="F1 failed after one pair") as caught:
        await service.score(task=task, response=Response(text="Value."), scoring_contract="f1-deep-v1")
    assert cancelled_pair.is_set()
    assert caught.value.judge_usage.call_count == 1
    assert caught.value.judge_usage.total_tokens == 12


async def test_pairwise_prompt_includes_v2_1_rules_and_preserves_v2_and_structured_contracts() -> None:
    """Pairwise prompt must carry the v2.1 rules and Norset example while preserving v2 and structured invariants."""
    rule1_anchor = (
        "Require proof or a research narrative only when requested; its absence does not prove the work was not done."
    )
    rule1_addition = (
        "Conversely, do not penalize an answer for providing an unrequested research narrative, "
        "verification breakdown, or longer explanation; when valid, extra verified detail is never a defect "
        "unless the query explicitly forbids it, though it never excuses or offsets a confirmed citation, "
        "evidence-support, or factual defect."
    )
    rule2_anchor = "A URL, filename, or absent image does not supply unseen contents or visual grounding."
    rule2_addition = (
        "When a resolved citation points to a bulk dataset, CSV/XLSX/archive, or paginated database whose "
        "excerpt shows headers, schema, or metadata rather than raw rows, missing rows in the short excerpt "
        "establish neither fabrication nor affirmative citation support for a specific numeric claim or "
        "ranking. Never prefer an abstention or refusal over an answer that supplies the requested results "
        "solely because short citation excerpts omit raw table rows."
    )
    norset_rationale = (
        "The second supplies the requested result from the resolved bulk CSV archive. Missing raw rows in a "
        "short header excerpt establish neither fabrication nor affirmative citation support for a specific "
        "number or ranking, and do not justify preferring a refusal."
    )

    plain_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="What is the top port?"),
        reference_answer=ReferenceAnswer(text="Port Halden [[1]]."),
    )
    plain_llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    plain_service = EvaluationScoringService(
        llm_provider=plain_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    await plain_service.score(task=plain_task, response=Response(text="Port Halden [[1]]."))

    system_prompt = plain_llm.requests[0].messages[0].content[0].text
    user_prompt = plain_llm.requests[0].messages[1].content[0].text
    assert user_prompt.count("Payload:\n") == 1
    prefix, _ = user_prompt.split("Payload:\n", 1)

    assert f"{rule1_anchor} {rule1_addition}\n" in prefix
    assert f"{rule2_anchor} {rule2_addition} Apply the system's exact positional citation rules;" in prefix
    assert "Do not invent a brevity requirement." in prefix
    assert "validated_citations[n-1]" in system_prompt
    assert "`[n]` is ordinary answer content, not a citation pointer." in system_prompt
    assert "Absence is neutral. Do not penalize an answer merely because `note` is null." in system_prompt
    assert (
        "It cannot replace, repair, or excuse a missing, invalid, factually wrong, or incomplete `answer_text`."
        in system_prompt
    )
    assert "Return JSON only with exactly one key: `preferred_position`." in system_prompt

    norset_marker = 'INPUT {"query":"From the annual Norset freight CSV archive,'
    pelunet_marker = "Supported optional staging advice does not compensate for the missing command.\n"
    assert prefix.index(pelunet_marker) < prefix.index(norset_marker)
    norset_lines = prefix[prefix.index(norset_marker) :].strip().splitlines()
    assert len(norset_lines) == 3
    norset_input = json.loads(norset_lines[0].removeprefix("INPUT "))
    norset_output = json.loads(norset_lines[1].removeprefix("OUTPUT "))
    assert norset_output == {"preferred_position": "second"}
    assert [a["validated_citations"][0]["url"] for a in norset_input["answers"]] == [
        "https://norset.invalid/freight-2030.csv",
        "https://norset.invalid/freight-2030.csv",
    ]
    assert norset_lines[2] == norset_rationale

    schema = {
        "type": "object",
        "properties": {"port": {"type": "string"}},
        "required": ["port"],
        "additionalProperties": False,
    }
    structured_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Return the top port.", output_schema=schema),
        reference_answer=ReferenceAnswer(text='{"port":"Port Halden"}'),
    )
    structured_llm = StubLlmProvider([("first", None, None), ("second", None, None)])
    structured_service = EvaluationScoringService(
        llm_provider=structured_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    await structured_service.score(task=structured_task, response=Response(output={"port": "Port Halden"}))

    structured_user = structured_llm.requests[0].messages[1].content[0].text
    assert structured_user.count("Payload:\n") == 1
    assert structured_user.index(norset_rationale) < structured_user.index("11. Require every field")
    assert structured_user.index("12. Structured output does not require") < structured_user.index("Payload:\n")
    assert _pairwise_payload(structured_llm.requests[0])["output_contract"] == schema


async def test_shared_pairwise_callers_apply_v2_1_prompt_with_swapped_orders_and_tie_symmetry() -> None:
    """Deep score, score_reference, and compare_quality share v2.1 prompt, swapped orders, and tie symmetry."""
    v2_1_markers = (
        "extra verified detail is never a defect unless the query explicitly forbids it",
        "Never prefer an abstention or refusal over an answer that supplies the requested results",
        "https://norset.invalid/freight-2030.csv",
    )

    def _assert_swapped_v2_1_requests(requests: list[object], first_text: str, second_text: str) -> None:
        assert len(requests) == 2
        for req in requests:
            user_prompt = req.messages[1].content[0].text
            for marker in v2_1_markers:
                assert marker in user_prompt
        forward = _pairwise_payload(requests[0])
        reverse = _pairwise_payload(requests[1])
        assert [a["answer_text"] for a in forward["answers"]] == [first_text, second_text]
        assert [a["answer_text"] for a in reverse["answers"]] == [second_text, first_text]

    # 1. Deep pairwise scoring (identical-position tie -> 0.5)
    score_llm = StubLlmProvider([("first", None, None), ("first", None, None)])
    score_service = EvaluationScoringService(
        llm_provider=score_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    score_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Compare ports."),
        reference_answer=ReferenceAnswer(text="Same answer."),
    )
    score_result = await score_service.score(task=score_task, response=Response(text="Same answer."))
    assert score_result.comparison_score == pytest.approx(0.5)
    assert score_result.total_score == pytest.approx(0.5)
    _assert_swapped_v2_1_requests(score_llm.requests, "Same answer.", "Same answer.")

    # 2a. Reference selection (deep task: F1 == 1.0 gate then swapped pairwise orders; tie -> 0.5)
    ref_llm = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[{"component_id": "port", "status": "correct"}],
                excessive_components=[],
            ),
            _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
            _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
        ]
    )
    ref_service = EvaluationScoringService(
        llm_provider=ref_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    ref_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Top port?", fast=False),
        reference_answer=ReferenceAnswer(text="Reference port."),
    )
    ref_result = await ref_service.score_reference(task=ref_task, response=Response(text="Candidate port."))
    assert ref_result.comparison_score == pytest.approx(0.5)
    assert ref_result.total_score == pytest.approx(0.5)
    assert ref_result.f1_score == pytest.approx(1.0)
    assert ref_result.f1_score_evidence is not None
    assert ref_result.scoring_version == F1_DEEP_SCORING_VERSION
    assert ref_llm.requests[0].use_case == "miner_task_fast_correctness_judge"
    _assert_swapped_v2_1_requests(ref_llm.requests[1:], "Candidate port.", "Reference port.")

    # 2b. Local pairwise reference helper (fast=True still uses both pairwise orders; tie -> 0.5)
    local_ref_llm = StubLlmProvider([("first", None, None), ("first", None, None)])
    local_ref_service = EvaluationScoringService(
        llm_provider=local_ref_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    local_ref_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Top port?", fast=True),
        reference_answer=ReferenceAnswer(text="Reference port."),
    )
    local_ref_result = await local_ref_service.score_pairwise_reference(
        task=local_ref_task, response=Response(text="Candidate port.")
    )
    assert local_ref_result.comparison_score == pytest.approx(0.5)
    assert local_ref_result.total_score == pytest.approx(0.5)
    _assert_swapped_v2_1_requests(local_ref_llm.requests, "Candidate port.", "Reference port.")

    # 3. Rating quality comparison (fast=True still uses both pairwise orders; tie -> quality_result == 0)
    rating_llm = StubLlmProvider([("first", None, None), ("first", None, None)])
    rating_service = EvaluationScoringService(
        llm_provider=rating_llm,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    rating_result = await rating_service.compare_quality(
        query=Query(text="Top port?", fast=True),
        first=Response(text="First port."),
        second=Response(text="Second port."),
    )
    assert rating_result.quality_result == 0
    assert rating_result.first_order_preference == "first"
    assert rating_result.second_order_preference == "first"
    _assert_swapped_v2_1_requests(rating_llm.requests, "First port.", "Second port.")


async def test_deep_f1_zero_recall_does_not_gate_pairwise_score() -> None:
    """Negative control: F1 recall == 0.0 must not hard-gate or zero out deep pairwise scoring."""
    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Analyze the open-ended freight trend.", fast=False),
        reference_answer=ReferenceAnswer(text="Reference framing."),
    )
    provider = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[
                    {"component_id": "item_a", "status": "omitted"},
                    {"component_id": "item_b", "status": "omitted"},
                ],
                excessive_components=[{"component_id": "alt_framing"}],
            ),
            _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
            _pairwise_response(preferred_position="second", reasoning_text=None, reasoning_tokens=None),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=provider,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    result = await service.score(
        task=task,
        response=Response(text="Persuasive alternative framing [[1]]."),
        scoring_contract="f1-deep-v1",
    )

    assert len(provider.requests) == 3
    assert result.score_breakdown.f1_score == 0.0
    assert result.comparison_score == pytest.approx(1.0)
    assert result.total_score == pytest.approx(1.0)
    assert result.scoring_version == "f1-deep-v1"
    for pairwise_request in provider.requests[1:]:
        assert "https://norset.invalid/freight-2030.csv" in pairwise_request.messages[1].content[0].text


async def test_judge_requests_disable_payload_observability_and_never_emit_sentinels_at_debug(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Judge LLM calls must suppress payload DEBUG logs while preserving structured evidence."""
    import json
    import logging

    from harnyx_commons.llm.provider import BaseLlmProvider
    from harnyx_commons.observability.logging import ExtrasFormatter

    sentinels = (
        "JUDGE-PROMPT-SENTINEL-1",
        "JUDGE-ANSWER-SENTINEL-2",
        "JUDGE-REF-SENTINEL-3",
        "JUDGE-RATIONALE-SENTINEL-4",
    )
    seen_requests: list[AbstractLlmRequest] = []

    class _RecordingProvider(BaseLlmProvider):
        def __init__(self) -> None:
            super().__init__(provider_label="chutes")

        async def _invoke(self, request: AbstractLlmRequest) -> LlmResponse:
            seen_requests.append(request)
            assert request.include_payloads_in_observability is False

            async def _call(_req: AbstractLlmRequest) -> LlmResponse:
                preferred = "first" if len(seen_requests) == 1 else "second"
                payload_json = _PairwisePreference(preferred_position=preferred).model_dump_json(by_alias=True)
                return LlmResponse(
                    id=f"judge-resp-{len(seen_requests)}",
                    choices=(
                        LlmChoice(
                            index=0,
                            message=LlmChoiceMessage(
                                role="assistant",
                                content=(LlmMessageContentPart(type="text", text=payload_json),),
                                reasoning=f"Judge rationale citing {sentinels[3]}",
                            ),
                        ),
                    ),
                    usage=LlmUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15, reasoning_tokens=12),
                    metadata={"raw_response": {"sentinel": sentinels[3]}},
                )

            return await self._call_with_retry(
                request,
                call_coro=_call,
                verifier=lambda _resp: (True, False, None),
            )

    task = MinerTask(
        task_id=uuid4(),
        query=Query(text=f"Customer private question {sentinels[0]}"),
        reference_answer=ReferenceAnswer(text=f"Reference answer {sentinels[2]}"),
    )
    service = EvaluationScoringService(
        llm_provider=_RecordingProvider(),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    llm_logger = logging.getLogger("harnyx_commons.llm.calls")
    previous_level = llm_logger.level
    previous_propagate = llm_logger.propagate
    llm_logger.addHandler(caplog.handler)
    llm_logger.setLevel(logging.DEBUG)
    llm_logger.propagate = False
    try:
        result = await service.score(
            task=task,
            response=Response(text=f"Miner response {sentinels[1]}"),
        )
    finally:
        llm_logger.removeHandler(caplog.handler)
        llm_logger.setLevel(previous_level)
        llm_logger.propagate = previous_propagate

    assert len(seen_requests) == 2
    assert result.comparison_score == pytest.approx(1.0)
    assert result.evaluation_trace is not None
    assert result.evaluation_trace.scoring_judge_status == "ok"

    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    formatter = ExtrasFormatter("%(message)s")
    llm_records = [record for record in caplog.records if record.name == "harnyx_commons.llm.calls"]
    assert any(record.msg == "llm.invoke.retry.complete" for record in llm_records)
    assert not any(record.msg.endswith(".details") for record in llm_records)
    serialized = "\n".join(formatter.format(record) for record in llm_records)
    for sentinel in sentinels:
        assert sentinel not in serialized
    for line in serialized.splitlines():
        parsed = json.loads(line)
        assert "json_fields" not in parsed


@pytest.mark.parametrize(
    ("expected_components", "excessive_components", "expected_f1"),
    [
        # 2/3 correct with 1 omission -> F1 = 0.8
        (
            [
                {"component_id": "c1", "status": "correct"},
                {"component_id": "c2", "status": "correct"},
                {"component_id": "c3", "status": "omitted"},
            ],
            [],
            0.8,
        ),
        # 2/3 correct with 1 wrong attempt -> F1 = 0.666667
        (
            [
                {"component_id": "c1", "status": "correct"},
                {"component_id": "c2", "status": "correct"},
                {"component_id": "c3", "status": "incorrect_attempted"},
            ],
            [],
            0.666667,
        ),
        # 3/3 correct with 1 excessive -> F1 = 0.857143
        (
            [
                {"component_id": "c1", "status": "correct"},
                {"component_id": "c2", "status": "correct"},
                {"component_id": "c3", "status": "correct"},
            ],
            [{"component_id": "extra_claim"}],
            0.857143,
        ),
        # 0/3 correct -> F1 = 0.0
        (
            [
                {"component_id": "c1", "status": "omitted"},
                {"component_id": "c2", "status": "omitted"},
                {"component_id": "c3", "status": "omitted"},
            ],
            [],
            0.0,
        ),
    ],
)
async def test_score_reference_short_circuits_pairwise_when_f1_below_one(
    expected_components: list[dict[str, str]],
    excessive_components: list[dict[str, str]],
    expected_f1: float,
) -> None:
    from harnyx_commons.domain.miner_task import ReferenceAnswerRubric
    from harnyx_commons.reference_selection import validate_reference_result

    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="List A, B, and C.", fast=False),
        reference_answer=ReferenceAnswer(
            text="A, B, and C.",
            rubric=ReferenceAnswerRubric(answer_components=("A", "B", "C"), scope="exact"),
        ),
    )
    provider = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=expected_components,
                excessive_components=excessive_components,
                reasoning_text="Internal fast judge chain of thought that must stay private",
            ),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=provider,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    breakdown = await service.score_reference(task=task, response=Response(text="Partial candidate"))

    assert len(provider.requests) == 1
    assert provider.requests[0].use_case == "miner_task_fast_correctness_judge"
    assert breakdown.comparison_score == 0.0
    assert breakdown.total_score == 0.0
    assert breakdown.scoring_version == F1_DEEP_SCORING_VERSION
    assert breakdown.reasoning is None
    assert breakdown.f1_score == pytest.approx(expected_f1)
    assert breakdown.f1_score_evidence is not None
    assert breakdown.fast_score_evidence is None
    assert validate_reference_result(breakdown, reference_answer=task.reference_answer) == breakdown


@pytest.mark.parametrize(
    ("pair_orders", "expected_comparison"),
    [
        (("second", "first"), 0.0),
        (("first", "first"), 0.5),
        (("first", "second"), 1.0),
    ],
)
async def test_score_reference_passes_f1_one_to_pairwise_for_loss_tie_and_win(
    pair_orders: tuple[str, str],
    expected_comparison: float,
) -> None:
    from harnyx_commons.domain.miner_task import ReferenceAnswerRubric
    from harnyx_commons.reference_selection import validate_reference_result

    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name X.", fast=False),
        reference_answer=ReferenceAnswer(
            text="X.",
            note="Opaque dataset note",
            rubric=ReferenceAnswerRubric(answer_components=("X",), scope="exact"),
        ),
    )
    provider = FastSequenceLlmProvider(
        [
            _fast_response(
                expected_components=[{"component_id": "c1", "status": "correct"}],
                excessive_components=[],
                reasoning_text="Fast reasoning should not appear in pair reasoning",
            ),
            _pairwise_response(preferred_position=pair_orders[0], reasoning_text="pair order 1", reasoning_tokens=5),
            _pairwise_response(preferred_position=pair_orders[1], reasoning_text="pair order 2", reasoning_tokens=7),
        ]
    )
    service = EvaluationScoringService(
        llm_provider=provider,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    breakdown = await service.score_reference(task=task, response=Response(text="X with details."))

    assert len(provider.requests) == 3
    assert breakdown.comparison_score == expected_comparison
    assert breakdown.total_score == expected_comparison
    assert breakdown.f1_score == 1.0
    assert breakdown.f1_score_evidence is not None
    assert breakdown.fast_score_evidence is None
    assert breakdown.scoring_version == F1_DEEP_SCORING_VERSION
    assert breakdown.reasoning is not None
    assert breakdown.reasoning.text == "pair order 1\n\n---\n\npair order 2"
    assert breakdown.reasoning.reasoning_tokens == 12
    for pair_req in provider.requests[1:]:
        pair_payload = _pairwise_payload(pair_req)
        for ans in pair_payload["answers"]:
            assert "rubric" not in ans
    assert validate_reference_result(breakdown, reference_answer=task.reference_answer) == breakdown


@pytest.mark.parametrize("mode", ["scope_only", "legacy_header", "absent_rubric"])
async def test_score_reference_handles_scope_only_legacy_header_and_absent_rubric(mode: str) -> None:
    from harnyx_commons.domain.miner_task import ReferenceAnswerRubric
    from harnyx_commons.miner_task_fast_scoring import format_author_reference_note
    from harnyx_commons.reference_selection import validate_reference_result

    if mode == "scope_only":
        reference = ReferenceAnswer(
            text="Tokyo",
            note="Supplementary prose",
            rubric=ReferenceAnswerRubric(scope="accept exact city name"),
        )
        expected_f1_components = [{"component_id": "city", "status": "correct"}]
    elif mode == "legacy_header":
        reference = ReferenceAnswer(
            text="Tokyo",
            note=format_author_reference_note(
                answer_components=["Tokyo"],
                scope="exact city",
                supplementary_note="Legacy supplementary prose",
            ),
            rubric=None,
        )
        expected_f1_components = [{"component_id": "c1", "status": "correct"}]
    else:
        reference = ReferenceAnswer(text="Tokyo", note="Plain prose", rubric=None)
        expected_f1_components = [{"component_id": "city", "status": "omitted"}]

    task = MinerTask(task_id=uuid4(), query=Query(text="Capital?", fast=False), reference_answer=reference)
    responses = [_fast_response(expected_components=expected_f1_components, excessive_components=[])]
    if mode != "absent_rubric":
        responses.extend(
            [
                _pairwise_response(preferred_position="first", reasoning_text=None, reasoning_tokens=None),
                _pairwise_response(preferred_position="second", reasoning_text=None, reasoning_tokens=None),
            ]
        )
    provider = FastSequenceLlmProvider(responses)
    service = EvaluationScoringService(
        llm_provider=provider,
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )

    breakdown = await service.score_reference(task=task, response=Response(text="Candidate"))
    f1_payload = _fast_payload(provider.requests[0])

    if mode == "scope_only":
        assert "author_rubric_components" not in f1_payload
        assert f1_payload["author_scope"] == "accept exact city name"
        assert len(provider.requests) == 3
        assert breakdown.comparison_score == 1.0
        assert breakdown.f1_score == 1.0
    elif mode == "legacy_header":
        assert f1_payload["author_rubric_components"] == [{"component_id": "c1", "requirement": "Tokyo"}]
        assert f1_payload["author_scope"] == "exact city"
        assert f1_payload["reference_note"] == "Legacy supplementary prose"
        assert len(provider.requests) == 3
        assert breakdown.comparison_score == 1.0
        # Pairwise renderer strips legacy rubric header cleanly.
        pair_payload = _pairwise_payload(provider.requests[1])
        assert pair_payload["answers"][1]["note"] == "Legacy supplementary prose"
    else:
        assert "author_rubric_components" not in f1_payload
        assert "author_scope" not in f1_payload
        assert len(provider.requests) == 1
        assert breakdown.comparison_score == 0.0
        assert breakdown.f1_score == 0.0
        assert breakdown.reasoning is None

    assert validate_reference_result(breakdown, reference_answer=task.reference_answer) == breakdown


async def test_score_reference_rejects_fast_task_and_propagates_judge_errors() -> None:
    from harnyx_commons.endpoint_answer import EndpointAnswer
    from harnyx_commons.reference_selection import ReferenceSelectionRequest

    fast_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Fast query", fast=True),
        reference_answer=ReferenceAnswer(text="Dataset"),
    )
    with pytest.raises(ValueError, match="deep"):
        ReferenceSelectionRequest(
            batch_id=uuid4(),
            task=fast_task,
            candidate=EndpointAnswer(
                assignment_id=uuid4(),
                expected_hotkey="miner",
                callback_body_utf8="{}",
                signature_hex="00",
                signed_callback_path="/callback",
                receipt_logs=(),
            ),
        )

    service = EvaluationScoringService(
        llm_provider=FastSequenceLlmProvider([]),
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    with pytest.raises(ValueError, match="deep"):
        await service.score_reference(task=fast_task, response=Response(text="Candidate"))

    class _FailingProvider:
        async def invoke(self, _request: object) -> LlmResponse:
            raise RuntimeError("judge backend down")

    failing_service = EvaluationScoringService(
        llm_provider=_FailingProvider(),  # type: ignore[arg-type]
        config=EvaluationScoringConfig(provider="chutes", model="judge-model"),
    )
    deep_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Deep query", fast=False),
        reference_answer=ReferenceAnswer(text="Dataset"),
    )
    with pytest.raises(RuntimeError, match="judge backend down"):
        await failing_service.score_reference(task=deep_task, response=Response(text="Candidate"))


def test_validate_reference_result_vs_stored_historical_invariants() -> None:
    from harnyx_commons.domain.miner_task import (
        FastScoreEvidence,
        FastScoreExpectedComponent,
        ReferenceAnswerRubric,
        ScoreBreakdown,
        ScorerReasoning,
    )
    from harnyx_commons.reference_selection import validate_reference_result, validate_stored_reference_result

    historical_pair_only = ScoreBreakdown(comparison_score=0.5, total_score=0.5, scoring_version="v1")
    assert validate_stored_reference_result(historical_pair_only) == historical_pair_only
    with pytest.raises(ValueError, match="scoring_version"):
        validate_reference_result(historical_pair_only)

    evidence_one = FastScoreEvidence(
        expected_components=(FastScoreExpectedComponent(component_id="c1", is_correct=True),),
        excessive_components=(),
        precision=1.0,
        recall=1.0,
    )
    # fast_score_evidence is always rejected.
    with_fast_evidence = ScoreBreakdown(
        comparison_score=1.0,
        total_score=1.0,
        scoring_version=F1_DEEP_SCORING_VERSION,
        fast_score_evidence=evidence_one,
        f1_score=1.0,
        f1_score_evidence=evidence_one,
    )
    with pytest.raises(ValueError):
        validate_stored_reference_result(with_fast_evidence)
    with pytest.raises(ValueError):
        validate_reference_result(with_fast_evidence)

    # Nonzero comparison with imperfect F1 is rejected on both new and stored validation.
    imperfect_evidence = FastScoreEvidence(
        expected_components=(
            FastScoreExpectedComponent(component_id="c1", is_correct=True),
            FastScoreExpectedComponent(component_id="c2", is_correct=False),
        ),
        excessive_components=(),
        precision=1.0,
        recall=0.5,
    )
    bad_nonzero = ScoreBreakdown(
        comparison_score=0.5,
        total_score=0.5,
        scoring_version=F1_DEEP_SCORING_VERSION,
        f1_score=0.666667,
        f1_score_evidence=imperfect_evidence,
    )
    with pytest.raises(ValueError, match="comparison_score 0.0"):
        validate_stored_reference_result(bad_nonzero)
    with pytest.raises(ValueError, match="comparison_score 0.0"):
        validate_reference_result(bad_nonzero)

    # Truncated rubric slots rejected when reference_answer has 2 components.
    two_slot_ref = ReferenceAnswer(
        text="A, B",
        rubric=ReferenceAnswerRubric(answer_components=("A", "B"), scope="exact"),
    )
    truncated = ScoreBreakdown(
        comparison_score=1.0,
        total_score=1.0,
        scoring_version=F1_DEEP_SCORING_VERSION,
        f1_score=1.0,
        f1_score_evidence=evidence_one,
    )
    with pytest.raises(ValueError, match="exact ordered rubric IDs"):
        validate_reference_result(truncated, reference_answer=two_slot_ref)

    # F1 rejection must not include reasoning.
    rejected_with_reasoning = ScoreBreakdown(
        comparison_score=0.0,
        total_score=0.0,
        scoring_version=F1_DEEP_SCORING_VERSION,
        reasoning=ScorerReasoning(text="should not be here"),
        f1_score=0.666667,
        f1_score_evidence=imperfect_evidence,
    )
    with pytest.raises(ValueError, match="reasoning"):
        validate_reference_result(rejected_with_reasoning, reference_answer=two_slot_ref)


def test_public_reference_judgment_redacts_free_form_f1_component_ids_to_positional_ids() -> None:
    from harnyx_commons.domain.miner_task import (
        FastScoreEvidence,
        FastScoreExcessiveComponent,
        FastScoreExpectedComponent,
        ScoreBreakdown,
    )
    from harnyx_commons.reference_selection import public_reference_judgment

    scope_sentinel = "PRIVATE-SCOPE-SENTINEL-TEXT"
    raw = ScoreBreakdown(
        comparison_score=0.0,
        total_score=0.0,
        scoring_version=F1_DEEP_SCORING_VERSION,
        f1_score=0.5,
        f1_score_evidence=FastScoreEvidence(
            expected_components=(
                FastScoreExpectedComponent(component_id=f"expected:{scope_sentinel}", is_correct=True),
                FastScoreExpectedComponent(component_id="second_slot", is_correct=False),
            ),
            excessive_components=(FastScoreExcessiveComponent(component_id=f"excessive:{scope_sentinel}"),),
            precision=0.5,
            recall=0.5,
        ),
    )

    projected = public_reference_judgment(raw)
    assert projected.f1_score == raw.f1_score
    assert projected.f1_score_evidence is not None
    assert projected.f1_score_evidence.precision == raw.f1_score_evidence.precision
    assert projected.f1_score_evidence.recall == raw.f1_score_evidence.recall
    assert [(c.component_id, c.is_correct) for c in projected.f1_score_evidence.expected_components] == [
        ("c1", True),
        ("c2", False),
    ]
    assert [c.component_id for c in projected.f1_score_evidence.excessive_components] == ["e1"]
    assert scope_sentinel not in projected.model_dump_json()

    # Historical pair-only result passes through unchanged.
    historical = ScoreBreakdown(comparison_score=0.5, total_score=0.5, scoring_version="v1")
    assert public_reference_judgment(historical) == historical


async def test_f1_deep_scoring_with_projection_spec_applies_typed_fk_penalties_and_keeps_pairwise_untouched() -> None:
    """End-to-end EvaluationScoringService reproduction for projected Fast F1 + typed FK penalties vs Deep Pairwise."""
    from harnyx_commons.miner_task_fast_scoring import FAST_JUDGE_SYSTEM_PROMPT
    from harnyx_commons.structured_output_projection import (
        LocalIdJoinSpec,
        StructuredOutputProjectionSpec,
    )
    from harnyx_miner_sdk.structured_output import compact_json

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["selected_ids", "people", "audit_narrative"],
        "additionalProperties": False,
        "properties": {
            "selected_ids": {"type": "array", "items": {"type": "string", "minLength": 1}},
            "people": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["person_id", "display_name", "bio"],
                    "additionalProperties": False,
                    "properties": {
                        "person_id": {"type": "string", "minLength": 1},
                        "display_name": {"type": "string", "minLength": 1},
                        "bio": {"type": "string", "minLength": 1},
                    },
                },
            },
            "audit_narrative": {"type": "string", "minLength": 1},
        },
    }
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="join0",
            ),
        ),
        rationale="Resolve selected_ids via people table.",
    )
    ref_doc = {
        "selected_ids": ["p1", "p2"],
        "people": [
            {"person_id": "p1", "display_name": "Alice", "bio": "Reference bio 1."},
            {"person_id": "p2", "display_name": "Bob", "bio": "Reference bio 2."},
            {"person_id": "p3", "display_name": "Unselected Distractor", "bio": "Reference distractor."},
        ],
        "audit_narrative": "Full reference narrative kept only for Deep Pairwise.",
    }
    miner_doc = {
        "selected_ids": ["p1", "p2", "p999"],
        "people": [
            {"person_id": "p1", "display_name": "Alice", "bio": "Miner bio 1a."},
            {"person_id": "p1", "display_name": "Fake Alice", "bio": "Miner bio 1b."},
            {"person_id": "p2", "display_name": "Bob", "bio": "Miner bio 2."},
            {"person_id": "p4", "display_name": "Unlinked Miner Distractor", "bio": "Distractor."},
        ],
        "audit_narrative": "Full miner narrative kept only for Deep Pairwise.",
    }
    enriched_scope = "Exact display names of the two selected people."
    full_ref_note = "Complete reference research report [[1]]."
    full_miner_note = "Complete miner research note [[1]]."
    cit = AnswerCitation(
        url="https://example.org/source",
        title="Source",
        excerpts=(CitationExcerpt(start=0, end=10, text="Alice Bob."),),
    )

    task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the two selected people.", output_schema=schema, fast=False),
        reference_answer=ReferenceAnswer(
            text=compact_json(ref_doc),
            note=full_ref_note,
            citations=(cit,),
            rubric=ReferenceAnswerRubric(
                answer_components=("Alice", "Bob"),
                scope=enriched_scope,
                projection_spec=spec,
            ),
        ),
    )
    miner_response = Response(output=miner_doc, note=full_miner_note, citations=(cit,))

    captured_requests: list[AbstractLlmRequest] = []

    class _ContractStubProvider:
        async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
            captured_requests.append(request)
            if request.use_case == "miner_task_fast_correctness_judge":
                assessment = FastJudgeAssessment.model_validate(
                    {
                        "expected_components": [
                            {"component_id": "c1", "status": "omitted"},
                            {"component_id": "c2", "status": "correct"},
                        ],
                        "excessive_components": [],
                    }
                )
                return LlmResponse(
                    id="fast-resp",
                    choices=(
                        LlmChoice(
                            index=0,
                            message=LlmChoiceMessage(role="assistant", content=()),
                        ),
                    ),
                    usage=LlmUsage(),
                    postprocessed=assessment,
                )
            return LlmResponse(
                id="pw-resp",
                choices=(
                    LlmChoice(
                        index=0,
                        message=LlmChoiceMessage(role="assistant", content=()),
                    ),
                ),
                usage=LlmUsage(),
                postprocessed=_PairwisePreference(preferred_position="first"),
            )

        async def aclose(self) -> None:
            return None

    service = EvaluationScoringService(
        llm_provider=_ContractStubProvider(),  # type: ignore[arg-type]
        config=EvaluationScoringConfig(provider="chutes", model="test-model"),
    )
    result = await service.score(
        task=task,
        response=miner_response,
        scoring_contract=F1_DEEP_SCORING_VERSION,
    )
    assert isinstance(result, miner_task_scoring.EvaluationScoringResult)
    evidence = result.score_breakdown.f1_score_evidence
    assert evidence is not None

    # Python deterministically injects both typed FK violations: 1 correct / (1 + 2 excessive) = 1/3 precision,
    # 1/2 recall -> F1 = 2 * (1/3) * (1/2) / (1/3 + 1/2) = 0.4
    assert [item.component_id for item in evidence.excessive_components] == [
        "fk_duplicate:j0:str:p1",
        "fk_unresolved:j0:str:p999",
    ]
    assert evidence.precision == pytest.approx(1 / 3)
    assert evidence.recall == pytest.approx(0.5)
    assert result.score_breakdown.f1_score == pytest.approx(0.4)

    fast_reqs = [req for req in captured_requests if req.use_case == "miner_task_fast_correctness_judge"]
    pw_reqs = [req for req in captured_requests if req.use_case == "miner_task_pairwise_judge"]
    assert len(fast_reqs) == 1
    assert len(pw_reqs) == 2

    # Fast judge receives clean projected Sub-JSON (markers & distractors stripped), omits output_contract,
    # keeps unchanged FAST_JUDGE_SYSTEM_PROMPT, and sets reference_note=None.
    fast_system = fast_reqs[0].messages[0].content[0].text
    fast_user = fast_reqs[0].messages[1].content[0].text
    assert fast_system == FAST_JUDGE_SYSTEM_PROMPT
    assert fast_user is not None
    fast_payload = json.loads(fast_user.removeprefix("Payload:\n"))
    assert fast_payload["reference_note"] is None
    assert fast_payload["author_scope"] == enriched_scope
    assert json.loads(fast_payload["reference_answer"]) == {
        "_resolved_join0": [
            {"_source_id": "p1", "display_name": "Alice"},
            {"_source_id": "p2", "display_name": "Bob"},
        ]
    }
    assert json.loads(fast_payload["miner_answer"]) == {
        "_resolved_join0": [{"_source_id": "p2", "display_name": "Bob"}]
    }
    assert "_duplicate_lookup_id" not in fast_payload["miner_answer"]
    assert "_unresolved_id" not in fast_payload["miner_answer"]
    assert "audit_narrative" not in fast_payload["miner_answer"]
    assert "output_contract" not in fast_payload

    # Deep Pairwise receives 100% untouched full schema, full JSONs, and full notes in both orders.
    for pw_req in pw_reqs:
        pw_user = pw_req.messages[1].content[0].text
        assert pw_user is not None
        pw_payload = json.loads(pw_user.split("Payload:\n", 1)[1])
        assert pw_payload["output_contract"] == schema
        answers_by_text = {entry["answer_text"]: entry["note"] for entry in pw_payload["answers"]}
        assert answers_by_text == {
            compact_json(ref_doc): full_ref_note,
            compact_json(miner_doc): full_miner_note,
        }


async def test_projection_expansion_bomb_gives_deterministic_zero_for_miner_and_fails_closed_for_reference() -> None:
    """Miner amplification bomb scores 0.0 with 0 judge calls; oversized reference raises ProjectionSpecError."""
    from harnyx_commons.structured_output_projection import (
        LocalIdJoinSpec,
        ProjectionSpecError,
        StructuredOutputProjectionSpec,
    )
    from harnyx_miner_sdk.structured_output import compact_json

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["selected_ids", "people"],
        "additionalProperties": False,
        "properties": {
            "selected_ids": {"type": "array", "items": {"type": "string"}},
            "people": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["person_id", "display_name"],
                    "additionalProperties": False,
                    "properties": {
                        "person_id": {"type": "string"},
                        "display_name": {"type": "string"},
                    },
                },
            },
        },
    }
    spec = StructuredOutputProjectionSpec(
        local_id_joins=(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label="people",
            ),
        )
    )
    clean_ref = {
        "selected_ids": ["p1"],
        "people": [{"person_id": "p1", "display_name": "Alice"}],
    }
    bomb_doc = {
        "selected_ids": ["p1"] * 500,
        "people": [{"person_id": "p1", "display_name": "A" * 2_000}],
    }
    assert len(compact_json(bomb_doc)) < 5_000

    class _ZeroCallProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def invoke(self, request: AbstractLlmRequest) -> LlmResponse:
            self.calls += 1
            raise AssertionError(f"LLM judge should not be called on expansion limit breach: {request.use_case}")

        async def aclose(self) -> None:
            return None

    provider = _ZeroCallProvider()
    service = EvaluationScoringService(
        llm_provider=provider,  # type: ignore[arg-type]
        config=EvaluationScoringConfig(provider="chutes", model="test-model"),
    )

    miner_bomb_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the selected person.", output_schema=schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(clean_ref),
            rubric=ReferenceAnswerRubric(
                answer_components=("Alice",),
                scope="Exact display name.",
                projection_spec=spec,
            ),
        ),
    )
    miner_result = await service.score(
        task=miner_bomb_task,
        response=Response(output=bomb_doc),
        scoring_contract=F1_DEEP_SCORING_VERSION,
    )
    assert provider.calls == 0
    assert isinstance(miner_result, miner_task_scoring.EvaluationScoringResult)
    assert miner_result.score_breakdown.total_score == 0.0
    assert miner_result.score_breakdown.f1_score == 0.0
    evidence = miner_result.score_breakdown.f1_score_evidence
    assert evidence is not None
    assert [(c.component_id, c.is_correct) for c in evidence.expected_components] == [("c1", False)]
    assert [c.component_id for c in evidence.excessive_components] == ["projection_expansion_limit_exceeded"]

    ref_bomb_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the selected person.", output_schema=schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(bomb_doc),
            rubric=ReferenceAnswerRubric(
                answer_components=("Alice",),
                scope="Exact display name.",
                projection_spec=spec,
            ),
        ),
    )
    with pytest.raises(ProjectionSpecError, match="reference answer projection exceeded expansion limit"):
        await service.score(
            task=ref_bomb_task,
            response=Response(output=clean_ref),
            scoring_contract=F1_DEEP_SCORING_VERSION,
        )
    assert provider.calls == 0

    # Aggregate FK violation bomb: 20 joins x 1,000 distinct dangling IDs -> deterministic 0.0, 0 judge calls.
    multi_join_spec = StructuredOutputProjectionSpec(
        local_id_joins=tuple(
            LocalIdJoinSpec(
                source_id_path="$.selected_ids[*]",
                lookup_collection_path="$.people[*]",
                lookup_id_field="person_id",
                lookup_extract_fields=("display_name",),
                label=f"j{idx}",
            )
            for idx in range(20)
        )
    )
    violation_bomb_task = MinerTask(
        task_id=uuid4(),
        query=Query(text="Name the selected person.", output_schema=schema, fast=True),
        reference_answer=ReferenceAnswer(
            text=compact_json(clean_ref),
            rubric=ReferenceAnswerRubric(
                answer_components=("Alice",),
                scope="Exact display name.",
                projection_spec=multi_join_spec,
            ),
        ),
    )
    violation_bomb_doc = {"selected_ids": [f"{i:x}" for i in range(1_000)], "people": []}
    assert len(compact_json(violation_bomb_doc)) <= 6_000
    violation_result = await service.score(
        task=violation_bomb_task,
        response=Response(output=violation_bomb_doc),
        scoring_contract=F1_DEEP_SCORING_VERSION,
    )
    assert provider.calls == 0
    assert isinstance(violation_result, miner_task_scoring.EvaluationScoringResult)
    assert violation_result.score_breakdown.total_score == 0.0
    assert violation_result.score_breakdown.f1_score == 0.0
    assert violation_result.score_breakdown.f1_score_evidence is not None
    assert [c.component_id for c in violation_result.score_breakdown.f1_score_evidence.excessive_components] == [
        "projection_expansion_limit_exceeded"
    ]
