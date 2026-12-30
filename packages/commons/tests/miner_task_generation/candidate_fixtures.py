from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from time import monotonic

from harnyx_commons.domain.miner_task import AnswerCitation, CitationExcerpt, ReferenceAnswer
from harnyx_commons.miner_task_fast_scoring import FastJudgeAssessment
from harnyx_commons.miner_task_generation.candidate_pipeline import CandidatePipeline
from harnyx_commons.miner_task_generation.contracts import (
    AgentResult,
    AuthorDeclaration,
    AuthorOutcome,
    AuthorReference,
    CandidateResult,
    CandidateSession,
    GenerationCheckpoint,
    QuestionDraft,
    StructuredQuestionDraft,
    TerminalReference,
)


def draft(structured=False):
    fields = dict(
        question="Which item is recorded?",
        answer="item",
        answer_components=["item"],
        scope="named edition",
        source_support=[{"url": "https://example.org/report", "evidence": "item"}],
        revision_note="Verified deciding passage",
    )
    if structured:
        return StructuredQuestionDraft(
            **fields,
            output_schema_json=json.dumps(
                {
                    "type": "object",
                    "properties": {"item": {"type": "string"}},
                    "required": ["item"],
                    "additionalProperties": False,
                }
            ),
            structured_answer_json='{"item":"item"}',
        )
    return QuestionDraft(**fields)


class FakeRunner:
    def __init__(self, *, correct=1, expected=3, failure=None):
        self.correct, self.expected, self.failure = correct, expected, failure
        self.calls = []
        self.solvers = set()
        self.assessors = set()
        self.solver_pair = asyncio.Event()
        self.assessment_pair = asyncio.Event()
        self.reference_calls = []
        self.reference_assessments = []

    async def invoke(self, role, message, session, deadline):
        self.calls.append((role, message))
        self.solvers.add(role)
        if len(self.solvers) == 2:
            self.solver_pair.set()
        await asyncio.wait_for(self.solver_pair.wait(), 1)
        if self.failure:
            raise self.failure
        return AgentResult(
            answer=role, provider_responses=[{"provider": "vertex", "response": {"text": "full evidence"}}]
        )

    async def assess(self, draft, result, session, deadline):
        self.assessors.add(result.answer)
        if len(self.assessors) == 2:
            self.assessment_pair.set()
        await asyncio.wait_for(self.assessment_pair.wait(), 1)
        return FastJudgeAssessment.model_validate(
            {
                "expected_components": [
                    {
                        "component_id": f"fact-{i}",
                        "status": "correct" if i < self.correct else "incorrect_attempted",
                    }
                    for i in range(self.expected)
                ],
                "excessive_components": [],
            }
        )

    async def aclose(self):
        pass

    async def assess_reference(self, draft, reference, session, deadline):
        self.reference_calls.append((draft.model_copy(deep=True), reference))
        if self.reference_assessments:
            return self.reference_assessments.pop(0)
        return FastJudgeAssessment.model_validate(
            {"expected_components": [{"component_id": "item", "status": "correct"}], "excessive_components": []}
        )


class FakeAuthor:
    def __init__(self, *, structured=False, rounds=1, duplicate=False, changed=False, status="completed", error=None):
        self.structured, self.rounds, self.duplicate, self.changed = structured, rounds, duplicate, changed
        self.status, self.error = status, error
        self.feedback = []
        self.sessions = []
        self.decisions = []

    async def run(self, *, session, mode, deadline, challenge, finish, checkpoint):
        self.sessions.append((session.task_id, mode, deadline))
        state = GenerationCheckpoint(
            candidate_id=session.task_id, prompt_sha256="hash", thread_id="thread", turn_id="turn", status="running"
        )
        await checkpoint(state)
        current = draft(mode == "structured")
        for number in range(1, self.rounds + 1):
            if number > 1:
                current.question = f"Revised question for round {number}"
            if self.duplicate:
                values = await asyncio.gather(challenge(current, number), challenge(current, number))
                assert values[0] is values[1]
                self.feedback.append(values[0])
            else:
                self.feedback.append(await challenge(current, number))
        if self.error:
            raise self.error
        if self.changed:
            current.answer = "changed"
            current.question = "Untested replacement question"
            current.source_support.clear()
            self.feedback[-1].record.draft.answer = "changed feedback object"
        declaration = AuthorDeclaration(
            status=self.status,
            reference=author_reference(mode == "structured") if self.status == "completed" else None,
            reconciliation="Constructed citations for the frozen key",
        )
        self.decisions.append(await finish(declaration))
        return AuthorOutcome(declaration, True, session.generation_checkpoint or state)

    async def aclose(self):
        pass


def author_reference(structured=False):
    return AuthorReference(
        answer_text=None if structured else "item [[1]]",
        note="The source identifies item [[1]]." if structured else None,
        citations=[
            AnswerCitation(url="https://example.org/report", excerpts=(CitationExcerpt(start=0, end=4, text="item"),))
        ],
    )


async def reference(draft, packet):
    return TerminalReference(reference_answer=ReferenceAnswer(text=draft.answer))


async def run(author=None, runner=None, *, render=reference, solver_miss_f1=None, on_draft_frozen=None, **kwargs):
    author, runner = author or FakeAuthor(), runner or FakeRunner()
    mode = "structured" if author.structured else "plain_text"
    session = CandidateSession(task_id="candidate", effective_date=datetime.now(UTC).date())
    result = CandidateResult(mode=mode, status="operational_failure")
    pipeline_kwargs = {} if solver_miss_f1 is None else {"solver_miss_f1": solver_miss_f1}
    if on_draft_frozen is not None:
        pipeline_kwargs["on_draft_frozen"] = on_draft_frozen
    return await CandidatePipeline(author=author, runner=runner, render_reference=render, **pipeline_kwargs).run(
        mode=mode, fast=True, session=session, result=result, deadline=monotonic() + 3, **kwargs
    )
