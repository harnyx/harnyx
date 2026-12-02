"""Strict wire models shared by the sandbox runtime and its HTTP client."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AdmissionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    workspace_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", exclude_if=lambda v: v is None)
    limit_seconds: float = Field(gt=0, allow_inf_nan=False)
    include_wait_in_budget: bool = False


class SandboxAdmission(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    workspace_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$", exclude_if=lambda v: v is None)
    reservation_id: str = Field(min_length=1)
    generation: str = Field(min_length=1)
    deadline_monotonic_ns: int = Field(gt=0)


EVALUATION_RESOURCE_POLICY_ENV = "SANDBOX_EVALUATION_RESOURCE_POLICY"
QUERY_CGROUP_ISOLATION_ENV = "SANDBOX_QUERY_CGROUP_ISOLATION"
QUERY_CGROUP_ISOLATION_LABEL = "ai.harnyx.sandbox.query-cgroup-isolation"
QUERY_CGROUP_ISOLATION_V1 = "v1"
SANDBOX_OOM_AFFECTED = "SandboxOomAffected"
SANDBOX_OOM_DRAINING = "SandboxOomDraining"


class SandboxResourceStatus(BaseModel):
    """Trusted control response; never accepted from a miner result."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    counter_status: Literal["ready", "unavailable", "disabled"]
    oom_kill_count: int = Field(ge=0)
    draining: bool
    leaf_oom_count: int = Field(default=0, ge=0)
