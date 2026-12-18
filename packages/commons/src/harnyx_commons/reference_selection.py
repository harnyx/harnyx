"""Private Platform-to-validator reference judging contract."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

from harnyx_commons.domain.miner_task import (
    F1_DEEP_SCORING_VERSION,
    FastScoreEvidence,
    FastScoreExcessiveComponent,
    FastScoreExpectedComponent,
    MinerTask,
    ReferenceAnswer,
    ScoreBreakdown,
)
from harnyx_commons.endpoint_answer import EndpointAnswer
from harnyx_commons.miner_task_fast_scoring import extract_reference_rubric_and_note


class ReferenceSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    batch_id: UUID
    task: MinerTask
    candidate: EndpointAnswer

    @model_validator(mode="after")
    def _reject_fast_task(self) -> ReferenceSelectionRequest:
        if self.task.query.fast:
            raise ValueError("reference selection only supports deep (fast=False) tasks")
        return self


def validate_stored_reference_result(result: ScoreBreakdown) -> ScoreBreakdown:
    """Validate a stored reference judgment, preserving historical pair-only completed rows."""
    if result.comparison_score not in (0.0, 0.5, 1.0) or result.fast_score_evidence is not None:
        raise ValueError("reference judging requires a complete two-order or F1-gated score")
    if result.f1_score is not None and result.f1_score < 1.0 and result.comparison_score != 0.0:
        raise ValueError("imperfect F1 reference result must have comparison_score 0.0")
    return result


def validate_reference_result(
    result: ScoreBreakdown,
    *,
    reference_answer: ReferenceAnswer | None = None,
) -> ScoreBreakdown:
    """Validate a new F1-gated reference judgment against the private reference contract."""
    validate_stored_reference_result(result)
    if result.scoring_version != F1_DEEP_SCORING_VERSION:
        raise ValueError(f"reference judging requires scoring_version={F1_DEEP_SCORING_VERSION!r}")
    if result.f1_score is None or result.f1_score_evidence is None:
        raise ValueError("reference judging requires paired F1 score and evidence")
    if result.f1_score < 1.0 and result.reasoning is not None:
        raise ValueError("F1-rejected reference result must not include pairwise reasoning")
    if reference_answer is not None:
        rubric_components, _, _ = extract_reference_rubric_and_note(reference_answer)
        if rubric_components:
            expected_ids = tuple(f"c{index}" for index in range(1, len(rubric_components) + 1))
            actual_ids = tuple(item.component_id for item in result.f1_score_evidence.expected_components)
            if actual_ids != expected_ids:
                raise ValueError(
                    "reference f1_score_evidence expected_components must match exact ordered rubric IDs "
                    f"{list(expected_ids)}; got {list(actual_ids)}"
                )
    return result


def _positional_fast_score_evidence(evidence: FastScoreEvidence) -> FastScoreEvidence:
    return FastScoreEvidence(
        expected_components=tuple(
            FastScoreExpectedComponent(component_id=f"c{index}", is_correct=item.is_correct)
            for index, item in enumerate(evidence.expected_components, start=1)
        ),
        excessive_components=tuple(
            FastScoreExcessiveComponent(component_id=f"e{index}")
            for index in range(1, len(evidence.excessive_components) + 1)
        ),
        precision=evidence.precision,
        recall=evidence.recall,
    )


def public_reference_judgment(result: ScoreBreakdown) -> ScoreBreakdown:
    """Project a reference judgment for public monitoring with positional-only F1 component IDs."""
    updates: dict[str, object] = {}
    if result.f1_score_evidence is not None:
        updates["f1_score_evidence"] = _positional_fast_score_evidence(result.f1_score_evidence)
    if result.fast_score_evidence is not None:
        updates["fast_score_evidence"] = _positional_fast_score_evidence(result.fast_score_evidence)
    if result.f1_score is not None and result.f1_score < 1.0 and result.reasoning is not None:
        updates["reasoning"] = None
    if not updates:
        return result
    return result.model_copy(update=updates)


__all__ = [
    "ReferenceSelectionRequest",
    "public_reference_judgment",
    "validate_reference_result",
    "validate_stored_reference_result",
]
