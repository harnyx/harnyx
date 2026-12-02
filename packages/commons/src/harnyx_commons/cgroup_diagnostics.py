"""Bounded validator cgroup-probe report carried by signed registration."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class CgroupProbeReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    probe_id: UUID
    checked_at: datetime
    status: Literal["succeeded", "failed", "skipped"]
    active_mode: Literal["isolated", "flat_fallback"]
    stage: str = Field(max_length=160)
    cleanup: Literal["succeeded", "not_needed", "unconfirmed"]
    query_memory_limits_mib: tuple[Annotated[int, Field(gt=0)], ...] = Field(min_length=1, max_length=10)
    details: str = Field(default="", max_length=12000)
    cleanup_details: str = Field(default="", max_length=12000)
    docker_engine_version: str | None = Field(default=None, max_length=128)
    docker_api_version: str | None = Field(default=None, max_length=128)
    cgroup_version: str | None = Field(default=None, max_length=32)
    cgroup_driver: str | None = Field(default=None, max_length=64)
    sandbox_image_id: str | None = Field(default=None, max_length=128)
    isolation_label: str | None = Field(default=None, max_length=64)
