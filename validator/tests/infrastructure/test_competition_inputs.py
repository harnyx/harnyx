"""Protect concurrent cache lifetime and cleanup of incomplete transfers."""

import hashlib
import logging
import os
from threading import Event

import httpx
import pytest

from harnyx_commons.domain.competition_input import CompetitionInputDownload
from harnyx_validator.infrastructure.competition_inputs import VerifiedInputFiles, stage_inputs


def test_verified_inputs_reuse_live_bytes_and_cancelled_transfers_leave_no_files(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="httpx")
    data = b"immutable"
    item = CompetitionInputDownload(filename="one", size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest(),
                                   download_url="https://fixture.invalid/one?X-Amz-Signature=private-fixture")
    stopped = Event()
    calls = 0

    def fetch(transport, request):
        nonlocal calls
        calls += 1
        if calls > 1:
            stopped.set()
        return httpx.Response(200, stream=httpx.ByteStream(data))

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fetch)
    cache = VerifiedInputFiles()
    first = stage_inputs(tmp_path, (item,), stopped, cache)
    second = stage_inputs(tmp_path, (item,), stopped, cache)
    assert "private-fixture" not in caplog.text
    assert calls == 1 and os.path.samefile(first / "one", second / "one")
    cache.forget(first)
    (first / "one").unlink()
    first.rmdir()
    assert (second / "one").read_bytes() == data
    other = item.model_copy(update={"filename": "next", "sha256": "a" * 64})
    with pytest.raises(InterruptedError):
        stage_inputs(tmp_path, (item, other), stopped, cache)
    assert list(tmp_path.iterdir()) == [second]


def test_filesystem_link_limit_preserves_distinct_valid_filenames(tmp_path, monkeypatch):
    import errno

    def link_limit(*args):
        raise OSError(errno.EMLINK, "filesystem link limit")

    def fetch(transport, request):
        return httpx.Response(200, stream=httpx.ByteStream(b""))

    monkeypatch.setattr(os, "link", link_limit)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fetch)
    first = CompetitionInputDownload(filename="first", size_bytes=0, sha256=hashlib.sha256(b"").hexdigest(),
                                    download_url="https://fixture.invalid/empty")
    directory = stage_inputs(tmp_path, (first, first.model_copy(update={"filename": "second"})),
                             Event(), VerifiedInputFiles())
    assert {entry.name: entry.read_bytes() for entry in directory.iterdir()} == {"first": b"", "second": b""}
