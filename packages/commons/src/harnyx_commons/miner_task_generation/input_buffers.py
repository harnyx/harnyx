"""Reserve generation-worker memory before a producer writes its selected files."""

import asyncio
import traceback
from collections.abc import Callable, Sequence

_MAX_INPUT_BYTES = 1024**3
# Cover a mutable production buffer and its immutable handoff plus per-file
# Python objects and the metadata used by the storage adapter.
_WORKER_BYTES = 2 * _MAX_INPUT_BYTES + 16 * 1024**2


def release_failed_input_frames(error: BaseException) -> None:
    """Keep diagnostics while releasing generated file bytes referenced by finished frames."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        pending.extend(cause for cause in (current.__cause__, current.__context__) if cause is not None)
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


class GenerationInputBudget:
    def __init__(self, capacity: int = _WORKER_BYTES) -> None:
        self.capacity = capacity
        self.available = capacity
        self.changed = asyncio.Event()

    async def acquire(self, size: int) -> None:
        if size > self.capacity:
            raise ValueError("input buffers exceed the worker memory allowance")
        while size > self.available:
            changed = self.changed
            await changed.wait()
        self.available -= size

    def release(self, size: int) -> None:
        self.available += size
        self.changed.set()
        self.changed = asyncio.Event()


class CandidateInputBuffers:
    def __init__(self, budget: GenerationInputBudget) -> None:
        self.budget = budget
        self.files: tuple[tuple[str, bytes], ...] = ()
        self._charge: int | None = None

    async def produce(
        self, files: Sequence[tuple[str, int, Callable[[memoryview], None]]],
    ) -> tuple[tuple[str, bytes], ...]:
        """Writers fill fixed-size buffers. One reservation covers the complete problem."""
        if self._charge is not None:
            raise RuntimeError("candidate already reserved its inputs")
        size = 0
        charge = 0
        for name, length, _ in files:
            if length < 0 or not name or name in {".", ".."} or any(c in name for c in ("/", "\\", "\x00")):
                raise ValueError("invalid generated input name or length")
            name_bytes = len(name.encode("utf-8"))
            if name_bytes > 255:
                raise ValueError("generated input filename exceeds 255 bytes")
            size += length
            charge += 2 * length + 2048 + 4 * name_bytes
        if size > _MAX_INPUT_BYTES:
            raise ValueError("generated problem exceeds its 1 GiB input limit")
        self._charge = 0  # Claim this candidate before waiting on the shared budget.
        try:
            await self.budget.acquire(charge)
            self._charge = charge
            if len({name for name, _, _ in files}) != len(files):
                raise ValueError("generated filenames must be distinct")
            self.files = tuple((name, self._render(length, writer)) for name, length, writer in files)
        except BaseException as error:
            release_failed_input_frames(error)
            self.close()
            raise
        return self.files

    @staticmethod
    def _render(size: int, write: Callable[[memoryview], None]) -> bytes:
        buffer = bytearray(size)
        with memoryview(buffer) as view:
            write(view)
        return bytes(buffer)

    def owns(self, files: tuple[tuple[str, bytes], ...]) -> bool:
        return len(files) == len(self.files) and all(
            name == expected_name and data is expected_data
            for (name, data), (expected_name, expected_data) in zip(files, self.files, strict=True)
        )

    def close(self) -> None:
        self.files = ()
        if self._charge:
            self.budget.release(self._charge)
        self._charge = None
