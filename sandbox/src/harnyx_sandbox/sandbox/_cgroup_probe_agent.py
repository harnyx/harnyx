"""Minimal built-in agent used by the validator startup cgroup v2 probe."""

from __future__ import annotations

from harnyx_miner_sdk.decorators import entrypoint


@entrypoint("cgroup_probe")
async def cgroup_probe(request: dict[str, object]) -> dict[str, object]:
    del request
    return {"ok": True}
