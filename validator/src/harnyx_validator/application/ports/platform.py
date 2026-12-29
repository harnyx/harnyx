"""Port definitions for interacting with the platform."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol
from uuid import UUID

from harnyx_commons.domain.tool_call import ToolExecutionFacts
from harnyx_commons.endpoint_execution import (
    EndpointAssignmentSnapshot,
    EndpointExecutionWork,
    EndpointFailureReport,
    EndpointResponseReport,
    EndpointStartReport,
)
from harnyx_commons.errors import ToolInvocationRejectedError
from harnyx_commons.json_types import JsonObject, JsonValue
from harnyx_commons.rating_competition import RatingJudgment, RatingWorkPage
from harnyx_commons.tools.provider_billing import ProviderBillingMetadata
from harnyx_commons.tools.types import ToolName
from harnyx_miner_sdk.endpoint_protocol import EndpointCallbackAcknowledgement, EndpointDelegation
from harnyx_miner_sdk.tools.image_models import ImageReference, ImageUploadRequest
from harnyx_miner_sdk.tools.llm_chat_stream_models import LlmChatOutputSink
from harnyx_validator.application.dto.evaluation import (
    MinerTaskWorkAssignment,
    PlatformOwnedTaskExecution,
    PlatformOwnedTaskResult,
)


class RatingJudgmentDeliveryRejectedError(RuntimeError):
    """Platform cannot accept this completed result; automatic retry cannot repair it."""


class EndpointPlatformPort(Protocol):
    async def start_endpoint(self, assignment_id: UUID, report: EndpointStartReport) -> EndpointExecutionWork: ...
    async def report_endpoint(
        self, assignment_id: UUID, report: EndpointResponseReport
    ) -> EndpointCallbackAcknowledgement: ...
    async def fail_endpoint(self, assignment_id: UUID, report: EndpointFailureReport) -> bool: ...
    async def saved_endpoint(
        self, assignment_id: UUID, delegation: EndpointDelegation
    ) -> EndpointAssignmentSnapshot: ...


class PlatformPort(EndpointPlatformPort, Protocol):
    """Abstract platform client capable of champion lookup and logging."""

    async def poll_rating_comparisons(self, *, after: UUID | None = None, limit: int = 100) -> RatingWorkPage:
        """Poll assigned ready comparisons without expiring outstanding work."""
        ...

    async def submit_rating_judgment(self, judgment: RatingJudgment) -> None:
        """Persist the first valid judgment; acknowledge identical retries."""
        ...

    def fetch_artifact(self, batch_id: UUID, artifact_id: UUID) -> bytes:
        """Download the python agent artifact for a given candidate in the batch."""
        ...

    def get_champion_weights(self) -> ChampionWeights:
        """Return platform-computed champion weights."""
        ...

    async def request_miner_task_work(
        self,
        *,
        target_concurrency: int,
        max_active_artifacts: int,
        active_attempts: Sequence[PlatformTaskAttemptIdentity],
        register_owner: bool = True,
    ) -> tuple[MinerTaskWorkAssignment, ...]:
        """Return platform-assigned attempts for current task and artifact capacity."""
        ...

    def submit_miner_task_work_results(
        self,
        results: Sequence[PlatformOwnedTaskResult],
    ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
        """Submit completed platform-assigned attempts."""
        ...

    def submit_miner_task_work_executions(
        self,
        executions: Sequence[PlatformOwnedTaskExecution],
    ) -> tuple[PlatformTaskResultAcknowledgement, ...]:
        """Submit completed platform-assigned execution evidence."""
        ...

    def request_scoreable_miner_task_work_executions(
        self,
        *,
        limit: int,
        active_scoring: Sequence[PlatformTaskAttemptIdentity],
    ) -> tuple[PlatformOwnedTaskExecution, ...]:
        """Return accepted execution evidence that still needs final scoring."""
        ...


class PlatformToolProxyPlatformPort(Protocol):
    """Async platform client for platform-tool-proxy token and execution calls."""

    async def upload_attempt_image(
        self, *, token: str, request: ImageUploadRequest, body: AsyncIterator[bytes], deadline: datetime,
    ) -> ImageReference: ...

    async def create_platform_tool_proxy_grant(
        self,
        *,
        batch_id: UUID,
        artifact_id: UUID,
        task_id: UUID,
        validator_session_id: UUID,
        attempt_number: int,
        assignment_token: str,
    ) -> PlatformToolProxyGrant:
        """Create a platform-tool-proxy grant for a validator-owned batch delivery."""
        ...

    async def execute_platform_tool_proxy_tool(
        self,
        *,
        token: str,
        uid: int,
        artifact_id: UUID,
        task_id: UUID,
        validator_session_id: UUID,
        attempt_number: int,
        receipt_id: str,
        receipt_started_at: datetime,
        receipt_issued_at: datetime,
        tool: ToolName,
        args: tuple[JsonValue, ...],
        kwargs: dict[str, JsonValue],
        transport_timeout_seconds: float,
        on_output: LlmChatOutputSink | None = None,
    ) -> PlatformToolProxyToolResult:
        """Execute a provider-backed tool through the platform tool proxy."""
        ...


@dataclass(frozen=True)
class ChampionWeights:
    champion_uid: int | None
    weights: dict[int, float]


class PlatformWeightsUnavailableError(RuntimeError):
    """Raised when platform has no safe weights for this submission tick."""


@dataclass(frozen=True)
class PlatformToolProxyGrant:
    token: str
    expires_at: datetime


class PlatformImageUploadRejectedError(ValueError):
    """The image upload request or body was rejected as invalid."""


class PlatformToolProxyInvocationError(ToolInvocationRejectedError):
    """Raised when platform-tool-proxy rejects a tool invocation for non-provider reasons."""

    def __init__(
        self, *, status_code: int, error_code: str | None, message: str, billing: ProviderBillingMetadata | None = None
    ) -> None:
        super().__init__(message, billing=billing)
        self.status_code = status_code
        self.error_code = error_code


class PlatformToolProxyGrantExhaustedError(PlatformToolProxyInvocationError):
    """Transient grant requests exhausted their retry or time budget."""

    def __init__(self, *, status_code: int, message: str) -> None:
        super().__init__(status_code=status_code, error_code="platform_tool_proxy_grant_failed", message=message)


class PlatformToolProxyControlError(PermissionError):
    """Raised when validator-local proxy control state denies invocation."""

    error_code = "platform_tool_proxy_denied"
    status_code = 403


class PlatformToolProxyTokenExpiredError(PlatformToolProxyControlError):
    """Raised when a non-renewable platform-tool-proxy token expires in-session."""


@dataclass(frozen=True)
class PlatformToolProxyToolResult:
    response: JsonObject
    execution: ToolExecutionFacts | None = None
    actual_cost_usd: float | None = None
    actual_cost_provider: str | None = None
    actual_cost_evidence: JsonObject | None = None
    reference_cost_usd: float | None = None


@dataclass(frozen=True)
class PlatformTaskAttemptIdentity:
    batch_id: UUID
    artifact_id: UUID
    task_id: UUID
    attempt_number: int
    validator_session_id: UUID | None = None


@dataclass(frozen=True)
class PlatformTaskResultAcknowledgement:
    batch_id: UUID
    artifact_id: UUID
    task_id: UUID
    attempt_number: int
    outcome: Literal["accepted", "rejected"]
    canonical: bool
    reason_code: str | None = None
    reason: str | None = None


__all__ = [
    "PlatformPort",
    "PlatformWeightsUnavailableError",
    "PlatformToolProxyPlatformPort",
    "ChampionWeights",
    "PlatformToolProxyControlError",
    "PlatformToolProxyGrant",
    "PlatformToolProxyGrantExhaustedError",
    "PlatformToolProxyInvocationError",
    "PlatformToolProxyTokenExpiredError",
    "PlatformToolProxyToolResult",
    "PlatformTaskAttemptIdentity",
    "PlatformTaskResultAcknowledgement",
]
