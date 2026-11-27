import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest

from harnyx_miner_sdk.endpoint_protocol import EndpointAssignment, query_digest
from harnyx_miner_sdk.query import Query

from .endpoint_input_fixtures import input_reader

pytestmark = pytest.mark.anyio("asyncio")


@pytest.fixture
def assignment():
    query = Query(text="Read the file")
    identity = uuid4()
    return EndpointAssignment(
        assignment_id=identity,
        query=query,
        query_digest=query_digest(query),
        expected_hotkey="miner",
        callback_url="https://validator.example/callback",
        search_url=f"https://platform.example/v1/endpoint-assignments/{identity}/search",
        endpoint_url="https://miner.example",
        nonce="a" * 64,
        expires_at=datetime.now(UTC) + timedelta(minutes=1),
    )


async def test_manifest_pages_unicode_and_empty_files(assignment):
    files = [(f"{i:04d} 한글😀", b"") for i in range(250)]
    reader, _, requests, _ = input_reader(assignment, files)
    page = json.loads(await reader.call("list_inputs", {"cursor": 224}))
    assert page["next_cursor"] is None and len(page["files"]) == 26
    assert page["files"][-1]["filename"] == files[-1][0]
    assert json.loads(await reader.call("read_input", {"handle": 249, "offset": 0, "length": 8}))["text"] == ""
    assert all(r.url.host == "platform.example" for r in requests)


async def test_reads_4k_of_a_gib_without_downloading_whole_object(assignment):
    def download(request):
        assert request.headers["Range"] == "bytes=32000-36095"
        return httpx.Response(
            206, headers={"Content-Range": f"bytes 32000-36095/{1024**3}"}, stream=httpx.ByteStream(b"x" * 4096)
        )

    reader, *_ = input_reader(assignment, [("big", b"")], download=download, size=1024**3)
    result = await reader.call("read_input", {"handle": 0, "offset": 32000, "length": 4096})
    assert json.loads(result) == {"text": "x" * 4096, "end": 36096}


@pytest.mark.parametrize(
    "status,interval,data",
    [
        (200, "", b"123"),
        (206, "bytes 1-3/4", b"234"),
        (206, "bytes 0-2/3", b"123"),
        (206, "bytes 0-2/4", b"12"),
        (206, "bytes 0-2/4", b"1234"),
    ],
)
async def test_rejects_bad_ranges(assignment, status, interval, data):
    reader, *_ = input_reader(
        assignment,
        [("data", b"1234")],
        download=lambda _: httpx.Response(status, headers={"Content-Range": interval}, stream=httpx.ByteStream(data)),
    )
    assert "error" in json.loads(await reader.call("read_input", {"handle": 0, "offset": 0, "length": 3}))


async def test_rejects_wrong_whole_content_duplicate_and_changed_manifest(assignment):
    reader, _, _, entries = input_reader(
        assignment,
        [("a", b"ok")],
        download=lambda _: httpx.Response(
            206, headers={"Content-Range": "bytes 0-1/2"}, stream=httpx.ByteStream(b"no")
        ),
    )
    assert "error" in json.loads(await reader.call("read_input", {"handle": 0, "offset": 0, "length": 100}))
    entries[0]["filename"] = "b"
    assert "error" in json.loads(await reader.call("list_inputs", {"cursor": 0}))
    reader, *_ = input_reader(assignment, [("a", b"a"), ("a", b"b")])
    assert "error" in json.loads(await reader.call("list_inputs", {"cursor": 0}))


async def test_resigns_expired_download_once_and_isolates_concurrent_reads(assignment):
    attempts = 0

    def download(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(403)
        return httpx.Response(206, headers={"Content-Range": "bytes 0-0/1"}, stream=httpx.ByteStream(b"X"))

    reader, _, requests, _ = input_reader(assignment, [("same", b"X")], download=download)
    other, *_ = input_reader(assignment, [("same", b"Y")])
    args = {"handle": 0, "offset": 0, "length": 1}
    results = await asyncio.gather(reader.call("read_input", args), other.call("read_input", args))
    assert [json.loads(r)["text"] for r in results] == ["X", "Y"]
    assert [r.url.host for r in requests] == ["platform.example", "objects.example"] * 2


async def test_cancelled_range_closes_stream_and_expired_assignment_never_fetches(assignment):
    started, closed = asyncio.Event(), asyncio.Event()

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            started.set()
            yield b"x"
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    reader, _, _, _ = input_reader(
        assignment,
        [("a", b"xy")],
        download=lambda _: httpx.Response(206, headers={"Content-Range": "bytes 0-1/2"}, stream=Stalled()),
    )
    operation = asyncio.create_task(reader.call("read_input", {"handle": 0, "offset": 0, "length": 2}))
    async with asyncio.timeout(3):
        await started.wait()
        operation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await operation
        assert closed.is_set()
    expired = assignment.model_copy(update={"expires_at": datetime.now(UTC) - timedelta(seconds=1)})
    reader, _, requests, _ = input_reader(expired, [("a", b"")])
    with pytest.raises(TimeoutError):
        await reader.call("list_inputs", {"cursor": 0})
    assert requests == []
