"""Temporary query directories and bounded, best-effort filesystem cleanup."""

from __future__ import annotations

import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore
from types import TracebackType

QUERY_WORKSPACE_ROOT = Path("/sandbox/queries")
logger = logging.getLogger(__name__)


class QueryWorkspaces:
    """Own directory cleanup independently of worker termination confirmation."""

    def __init__(self, root: Path = QUERY_WORKSPACE_ROOT) -> None:
        self.root = root
        self._capacity = BoundedSemaphore(10)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="query-files")

    def prepare(self) -> str:
        # Never create the root: a missing mount must fail, not fall back to rootfs.
        path = tempfile.mkdtemp(prefix="query-", dir=self.root)
        try:
            with tempfile.TemporaryFile(dir=path):
                pass
        except OSError:
            self.remove_later(path)
            raise
        return path

    def prepared(self, key: str) -> str:
        path = self.root / key
        info = path.lstat()
        if info.st_uid != 0 or not stat.S_ISDIR(info.st_mode) or not (info.st_mode & stat.S_ISVTX):
            raise RuntimeError("invalid protected competition workspace")
        entry = path / "input"
        if not entry.is_symlink() or entry.lstat().st_uid != 0 or not entry.is_dir():
            raise RuntimeError("missing verified competition inputs")
        return str(path)

    def remove_later(self, path: str) -> None:
        if not self._capacity.acquire(blocking=False):
            logger.warning("query file cleanup deferred to volume removal", extra={"workspace": path})
            return
        try:
            future = self._executor.submit(self._remove, path)
        except RuntimeError:
            self._capacity.release()
            logger.warning("query file cleanup unavailable; retaining files", extra={"workspace": path})
            return
        future.add_done_callback(self._finished)

    def _finished(self, future: Future[None]) -> None:
        self._capacity.release()
        if not future.cancelled() and future.exception() is not None:
            logger.warning("query file cleanup failed", exc_info=future.exception())

    @staticmethod
    def _remove(path: str) -> None:
        def onerror(
            function: Callable[..., object],
            failed_path: str,
            error: tuple[type[BaseException], BaseException, TracebackType | None],
        ) -> None:
            if not isinstance(error[1], FileNotFoundError):
                logger.warning(
                    "query file removal failed", extra={"workspace": path, "path": failed_path}, exc_info=error,
                )

        # Python's fd-based rmtree does not traverse substituted symlinks on Linux.
        if os.path.ismount("/sandbox/problem-inputs"):
            # The protected directory and input entry retire with the loop volume.
            for entry in Path(path).iterdir():
                if entry.name == "input":
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, onerror=onerror)
                else:
                    entry.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, onerror=onerror)

    def close(self) -> None:
        # Container removal owns leftovers; do not hold shutdown for pending files.
        self._executor.shutdown(wait=False, cancel_futures=True)
