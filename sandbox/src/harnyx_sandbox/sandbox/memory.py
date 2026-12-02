"""Read positive OOM evidence from this sandbox's cgroup v2 hierarchy."""

from __future__ import annotations

from pathlib import Path

from harnyx_miner_sdk.sandbox_protocol import SandboxResourceStatus
from harnyx_sandbox.sandbox.query_slots import (
    CgroupMemoryEvents,
    QuerySlots,
    read_memory_events,
    resolve_own_cgroup_dir,
)

_ZERO_EVENTS = CgroupMemoryEvents(oom=0, oom_kill=0, oom_group_kill=0)


def _assert_monotonic(previous: CgroupMemoryEvents, current: CgroupMemoryEvents) -> None:
    if (
        current.oom < previous.oom
        or current.oom_kill < previous.oom_kill
        or current.oom_group_kill < previous.oom_group_kill
    ):
        raise RuntimeError("sandbox OOM counter moved backwards")


class EvaluationMemoryState:
    """Latch container-wide OOM while isolating clean single-query leaf OOMs.

    In legacy flat mode (``query_slots is None``), any positive ``oom_kill`` on
    the container's own cgroup permanently drains the sandbox.

    In per-request leaf isolation mode (``query_slots is not None``), every
    query runs inside a dedicated ``query{i}`` leaf with ``memory.oom.group=1``
    while the supervisor and compiler live in ``control``. Any OOM on
    ``control`` or the container parent, any idle-leaf activity, any
    non-monotonic counter, or any active-slot event that is not a single clean
    leaf-local group kill (``inv_oom == 1``, ``inv_group == 1``, ``inv_kill >= 1``)
    latches container-wide draining so compound or ancestor OOMs on reused
    slots always fail safe.
    """

    def __init__(self, counter: Path | None = None, *, query_slots: QuerySlots | None = None) -> None:
        self.counter = counter or self._own_counter()
        self._query_slots = query_slots
        self.parent_counter: Path | None = None
        if query_slots is not None:
            self.parent_counter = query_slots.cgroup_root / "memory.events.local"
            if self.parent_counter == self.counter:
                raise RuntimeError("control and parent cgroup memory counters must be distinct")
        self.oom_kill_count = 0
        self.leaf_oom_count = 0
        self.draining = False
        self._control_last = _ZERO_EVENTS
        self._parent_last = _ZERO_EVENTS
        self._initialized = False
        self.refresh()
        self._initialized = True

    @staticmethod
    def _own_counter() -> Path:
        return resolve_own_cgroup_dir() / "memory.events.local"

    def refresh(self) -> SandboxResourceStatus:
        if self._query_slots is None:
            return self._refresh_flat()
        return self._refresh_isolated()

    def _refresh_flat(self) -> SandboxResourceStatus:
        counts = dict(line.split() for line in self.counter.read_text().splitlines())
        count = int(counts["oom_kill"])
        if count < self.oom_kill_count:
            raise RuntimeError("sandbox OOM counter moved backwards")
        self.oom_kill_count = count
        self.draining |= count > 0
        return SandboxResourceStatus(counter_status="ready", oom_kill_count=count, draining=self.draining)

    def _refresh_isolated(self) -> SandboxResourceStatus:
        assert self._query_slots is not None
        assert self.parent_counter is not None
        control = read_memory_events(self.counter)
        parent = read_memory_events(self.parent_counter)
        _assert_monotonic(self._control_last, control)
        _assert_monotonic(self._parent_last, parent)
        self._control_last = control
        self._parent_last = parent

        container_events = (
            control.oom
            + control.oom_kill
            + control.oom_group_kill
            + parent.oom
            + parent.oom_kill
            + parent.oom_group_kill
        )
        if container_events < self.oom_kill_count:
            raise RuntimeError("sandbox OOM counter moved backwards")
        self.oom_kill_count = container_events
        if container_events > 0:
            self.draining = True

        for slot in self._query_slots.slots:
            current = read_memory_events(slot.path / "memory.events.local")
            _assert_monotonic(slot.last_observed, current)
            slot.last_observed = current

            if not self._initialized:
                if current != _ZERO_EVENTS:
                    self.draining = True
                continue

            if slot.anomalous:
                self.draining = True
                continue

            if slot.owner_key is None:
                if current != slot.idle_baseline:
                    self.draining = True
                continue

            baseline = slot.claim_baseline
            if baseline is None:
                self.draining = True
                continue

            inv_oom = current.oom - baseline.oom
            inv_kill = current.oom_kill - baseline.oom_kill
            inv_group = current.oom_group_kill - baseline.oom_group_kill

            if inv_oom == 0 and inv_kill == 0 and inv_group == 0:
                continue

            if inv_oom == 1 and inv_group == 1 and inv_kill >= 1:
                if not slot.oom_confirmed:
                    slot.oom_confirmed = True
                    self.leaf_oom_count += 1
                if slot.post_empty_kill is not None:
                    if current.oom_kill > slot.post_empty_kill:
                        self.draining = True
                elif not self._query_slots.is_populated(slot):
                    slot.post_empty_kill = current.oom_kill
                continue

            if inv_oom == 1 and inv_group == 0 and inv_kill == 0:
                # Kernel increments oom microseconds before oom_kill/oom_group_kill.
                # Only tolerate this intermediate state while a worker is still present.
                if not self._query_slots.is_populated(slot):
                    self.draining = True
                continue

            # Any other delta (e.g., ancestor/host kill on a reused slot with inv_oom==0,
            # overlapping double OOM with inv_oom>1, or non-group kill) must fail safe.
            self.draining = True

        return SandboxResourceStatus(
            counter_status="ready",
            oom_kill_count=self.oom_kill_count,
            draining=self.draining,
            leaf_oom_count=self.leaf_oom_count,
        )

    def finalize_slot(self, reservation_id: str) -> None:
        """Verify final leaf counters after confirmed empty exit and release ownership."""
        if self._query_slots is None:
            return
        slot = self._query_slots.slot_for(reservation_id)
        if slot is None:
            return
        try:
            self.refresh()
            if self._query_slots.is_populated(slot):
                self.draining = True
                raise RuntimeError("cannot release populated query cgroup leaf")
            if slot.claim_baseline is not None:
                inv_oom = slot.last_observed.oom - slot.claim_baseline.oom
                inv_kill = slot.last_observed.oom_kill - slot.claim_baseline.oom_kill
                inv_group = slot.last_observed.oom_group_kill - slot.claim_baseline.oom_group_kill
                if inv_oom == 1 and inv_kill == 0 and inv_group == 0:
                    self.draining = True
            self._query_slots.release(reservation_id, finalized_events=slot.last_observed)
        except (OSError, ValueError, KeyError, RuntimeError):
            self.draining = True
            raise
