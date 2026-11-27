"""Verified, read-only downloads staged outside an artifact's loop filesystem."""

import errno
import hashlib
import os
import shutil
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Event, Lock
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from harnyx_commons.domain.competition_input import CompetitionInputDownload


class VerifiedInputFiles:
    """Hard-link verified bytes across live read-only staging directories on the same volume."""
    def __init__(self) -> None:
        self._paths: dict[tuple[str, int], set[Path]] = {}
        self._directories: dict[Path, list[tuple[tuple[str, int], Path]]] = {}
        self._lock = Lock()

    def link(self, file: CompetitionInputDownload, target: Path, *, downloaded: bool = False) -> bool:
        key = (file.sha256, file.size_bytes)
        with self._lock:
            paths = self._paths.get(key)
            if paths:
                link = target.parent / uuid4().hex if downloaded else target
                try:
                    os.link(next(iter(paths)), link)
                except OSError as exc:
                    if exc.errno not in (errno.EMLINK, errno.EXDEV):
                        raise
                    if not downloaded:
                        return False
                else:
                    if downloaded:
                        link.replace(target)
            elif not downloaded:
                return False
            self._paths.setdefault(key, set()).add(target)
            self._directories.setdefault(target.parent, []).append((key, target))
            return True

    def forget(self, directory: Path) -> None:
        with self._lock:
            for key, path in self._directories.pop(directory, []):
                paths = self._paths[key]
                paths.remove(path)
                if not paths:
                    del self._paths[key]


def stage_inputs(
    root: Path, files: tuple[CompetitionInputDownload, ...], stopped: Event, cache: VerifiedInputFiles,
) -> Path:
    if len({f.filename for f in files}) != len(files) or sum(f.size_bytes for f in files) > 1024**3:
        raise ValueError("invalid competition input manifest")
    destination = Path(tempfile.mkdtemp(dir=root))
    destination.chmod(0o755)
    try:
        if not files:
            return destination
        # The HTTPX client logs the full request URL at INFO. Send signed GETs through its transport directly.
        with httpx.HTTPTransport(trust_env=False) as transport:
            for file in files:
                if stopped.is_set():
                    raise InterruptedError("competition input preparation cancelled")
                url = urlsplit(file.download_url)
                if url.scheme != "https" or not url.hostname or url.username or url.password or url.fragment:
                    raise ValueError("invalid competition input download URL")
                target = destination / file.filename
                if cache.link(file, target):
                    continue
                digest = hashlib.sha256()
                size = 0
                try:
                    request = httpx.Request(
                        "GET", file.download_url, extensions={"timeout": httpx.Timeout(30).as_dict()}
                    )
                    with closing(transport.handle_request(request)) as response, target.open("xb") as stream:
                        if response.status_code != 200:
                            raise ValueError("competition input download rejected")
                        for chunk in response.iter_raw():
                            if stopped.is_set():
                                raise InterruptedError("competition input preparation cancelled")
                            size += len(chunk)
                            if size > file.size_bytes:
                                raise ValueError("competition input exceeded declared size")
                            stream.write(chunk)
                            digest.update(chunk)
                except httpx.HTTPError:
                    raise RuntimeError("competition input transfer failed") from None
                if size != file.size_bytes or digest.hexdigest() != file.sha256:
                    raise ValueError("competition input verification failed")
                target.chmod(0o444)
                cache.link(file, target, downloaded=True)
    except BaseException:
        cache.forget(destination)
        shutil.rmtree(destination)
        raise
    return destination
