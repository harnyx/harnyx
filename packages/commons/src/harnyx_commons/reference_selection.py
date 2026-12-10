"""Private Platform-to-validator reference judging contract."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from harnyx_commons.domain.miner_task import (
    MinerTask,
    PublicMinerTask,
    ScoreBreakdown,
)
from harnyx_commons.endpoint_answer import EndpointAnswer
from harnyx_commons.miner_task_fast_scoring import public_reference_answer


class ReferenceSelectionTask(PublicMinerTask):
    """Pairwise reference-selection task carrying an already-projected opaque reference answer."""

    @classmethod
    def from_miner_task(cls, task: MinerTask | PublicMinerTask) -> ReferenceSelectionTask:
        reference_answer = (
            task.reference_answer
            if isinstance(task, PublicMinerTask)
            else public_reference_answer(task.reference_answer)
        )
        return cls(
            task_id=task.task_id,
            query=task.query,
            reference_answer=reference_answer,
            budget_usd=task.budget_usd,
            timeout_seconds=task.timeout_seconds,
        )


class ReferenceSelectionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    batch_id: UUID
    task: ReferenceSelectionTask
    candidate: EndpointAnswer


def validate_reference_result(result: ScoreBreakdown) -> ScoreBreakdown:
    if result.comparison_score not in (0.0, 0.5, 1.0) or result.fast_score_evidence is not None:
        raise ValueError("reference judging requires a complete two-order score")
    return result


__all__ = [
    "ReferenceSelectionRequest",
    "ReferenceSelectionTask",
    "validate_reference_result",
]
